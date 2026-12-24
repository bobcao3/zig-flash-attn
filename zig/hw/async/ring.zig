pub fn Ring(comptime count: u32) type {
    return struct {
        index: u32 = 0,
        phase: u32 = 0,

        const State = @This();

        pub fn advance(state: *State) void {
            const wraps = state.index + 1 == count;
            state.index = if (wraps) 0 else state.index + 1;
            state.phase ^= @intFromBool(wraps);
        }

        pub fn next(state: State) State {
            var copy = state;
            copy.advance();
            return copy;
        }
    };
}
