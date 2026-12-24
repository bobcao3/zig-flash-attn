const nvptx = @import("std").nvptx;
const hw_base = @import("hw_base");
const attn = @import("attn");

const BackwardParams = attn.BackwardParams;
const thread = hw_base.thread;

pub fn FlashAttnBwdSm80Kernel(comptime Components: type) type {
    return struct {
        pub fn run(params: BackwardParams, args: Components.Args) void {
            if (Components.pdl) {
                nvptx.griddepcontrol(.launch_dependents);
                if (Components.waits_for_scheduler_metadata) nvptx.griddepcontrol(.wait);
            }
            var work = Components.decodeWork(params) orelse {
                if (Components.pdl) nvptx.griddepcontrol(.wait);
                return;
            };
            var load = Components.Load.init(params, args, &work);
            load.start(&work);
            if (Components.pdl) nvptx.griddepcontrol(.wait);
            const operands: Components.Operands = .init();
            const values = Components.loadValues(&operands);
            var gradients = Components.zeroDkv();
            if (Components.inter_sequence) {
                while (true) {
                    iterate(params, &work, &load, &operands, &values, &gradients);
                    if (!work.nextSegment(params)) break;
                    load.restart(&work);
                }
            } else iterate(params, &work, &load, &operands, &values, &gradients);
            Components.drainDq();
            Components.storeGradients(params, &work, gradients);
        }

        inline fn iterate(
            params: BackwardParams,
            work: *const Components.Work,
            load: *const Components.Load,
            operands: *const Components.Operands,
            values: *const Components.Values,
            gradients: *Components.DkvAccumulators,
        ) void {
            const iterations = work.iterations();
            const scheduled = @hasDecl(Components.Load, "Steps");
            const Steps = if (scheduled) Components.Load.Steps(Components) else void;
            const dq_first = scheduled and Steps.schedule.interleaved_dq_reduction and
                thread.warp() >= Components.thread_count / 64;
            var iteration: u32 = 0;
            while (iteration < iterations) : (iteration += 1) {
                const step = work.branchedStep(iteration);
                const rows = step.block_info.row_count;
                load.prefetch(iteration + 1, iterations, work);
                const probabilities =
                    Components.computeProbabilities(
                        params,
                        iteration,
                        work,
                        step,
                        load,
                        operands,
                        values,
                    );
                const pivot_sums = Components.storePdS(probabilities, operands);
                if (scheduled) {
                    Steps.loopBarrier();
                } else {
                    nvptx.barrierSyncAligned(.work_group, null);
                }
                if (dq_first) {
                    Steps.accumulateDqAndDkv(
                        params,
                        work,
                        step,
                        gradients,
                        load,
                        iteration,
                        operands,
                    );
                } else if (Components.alternate_gradient_order and
                    thread.warp() >= Components.thread_count / 64)
                {
                    Components.accumulateDq(params, work, step, load, iteration, operands);
                    Components.accumulateDkv(gradients, load, iteration, operands, {}, rows);
                } else if (Components.alternate_gradient_order) {
                    Components.accumulateDkv(gradients, load, iteration, operands, {}, rows);
                    Components.accumulateDq(params, work, step, load, iteration, operands);
                } else if (scheduled and Steps.schedule.double_buffered_query) {
                    Steps.accumulateDvAndRelease(
                        gradients,
                        load,
                        iteration,
                        iterations,
                        work,
                        operands,
                        rows,
                    );
                    Components.accumulateDq(params, work, step, load, iteration, operands);
                    Steps.accumulateDk(gradients, iteration, operands, rows);
                } else {
                    Components.accumulateDkv(gradients, load, iteration, operands, {}, rows);
                    load.release(iteration, iterations, work);
                    Components.accumulateDq(params, work, step, load, iteration, operands);
                }
                Components.finishPivots(params, work, step, operands, pivot_sums);
                load.finish(iteration, iterations, work);
            }
        }
    };
}
