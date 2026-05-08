//! Single-thread FLUX VM interpreter.
//!
//! Stack-based, deterministic, bounded execution.
//! Designed to map 1:1 to a CUDA thread.

use crate::opcodes::*;

const MAX_STACK: usize = 64;
const MAX_PROGRAM: usize = 256;

/// FLUX VM state — one per program
#[derive(Debug, Clone)]
pub struct FluxVM {
    /// Program bytecode
    pub program: Vec<u8>,
    /// Stack (fixed size)
    stack: [i64; MAX_STACK],
    /// Stack pointer (next free slot)
    sp: usize,
    /// Program counter
    pc: usize,
    /// Error mask accumulator
    error_mask: u32,
    /// Bit index for error mask
    bit_index: u32,
    /// Execution halted
    halted: bool,
    /// Cycle count (for WCET)
    pub cycles: u32,
    /// Sensor readings (simulated)
    pub sensors: [i64; 12],
}

impl FluxVM {
    pub fn new(program: Vec<u8>) -> Self {
        FluxVM {
            program,
            stack: [0; MAX_STACK],
            sp: 0,
            pc: 0,
            error_mask: 0,
            bit_index: 0,
            halted: false,
            cycles: 0,
            sensors: [0; 12],
        }
    }

    /// Load sensor readings for SENSOR_READ opcode
    pub fn load_sensors(&mut self, readings: &[i64]) {
        let n = readings.len().min(12);
        self.sensors[..n].copy_from_slice(&readings[..n]);
    }

    fn push(&mut self, v: i64) {
        if self.sp < MAX_STACK {
            self.stack[self.sp] = v;
            self.sp += 1;
        }
    }

    fn pop(&mut self) -> i64 {
        if self.sp > 0 {
            self.sp -= 1;
            self.stack[self.sp]
        } else {
            0
        }
    }

    fn peek(&self, n: usize) -> i64 {
        if n < self.sp {
            self.stack[self.sp - 1 - n]
        } else {
            0
        }
    }

    /// Read the next byte from program (operand)
    fn next_byte(&mut self) -> u8 {
        let b = self.program.get(self.pc).copied().unwrap_or(HALT);
        self.pc += 1;
        b
    }

    fn next_i64(&mut self) -> i64 {
        let b0 = self.next_byte() as i64;
        let b1 = self.next_byte() as i64;
        let b2 = self.next_byte() as i64;
        let b3 = self.next_byte() as i64;
        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    }

    /// Execute one instruction. Returns false if halted.
    pub fn step(&mut self) -> bool {
        if self.halted || self.pc >= self.program.len() {
            self.halted = true;
            return false;
        }

        let opcode = self.next_byte();
        self.cycles += 1;

        match opcode {
            NOP => {},
            PUSH => {
                let v = self.next_i64();
                self.push(v);
            }
            POP => { self.pop(); }
            DUP => {
                let v = self.peek(0);
                self.push(v);
            }
            SWAP => {
                let a = self.pop();
                let b = self.pop();
                self.push(a);
                self.push(b);
            }
            ADD => {
                let b = self.pop();
                let a = self.pop();
                self.push(a.wrapping_add(b));
            }
            SUB => {
                let b = self.pop();
                let a = self.pop();
                self.push(a.wrapping_sub(b));
            }
            MUL => {
                let b = self.pop();
                let a = self.pop();
                self.push(a.wrapping_mul(b));
            }
            DIV => {
                let b = self.pop();
                let a = self.pop();
                if b != 0 { self.push(a / b); }
            }
            NEG => {
                let a = self.pop();
                self.push(-a);
            }
            INC => {
                let a = self.pop();
                self.push(a + 1);
            }
            DEC => {
                let a = self.pop();
                self.push(a - 1);
            }
            ABS => {
                let a = self.pop();
                self.push(a.abs());
            }
            EQ => {
                let b = self.pop();
                let a = self.pop();
                self.push(if a == b { 1 } else { 0 });
            }
            NEQ => {
                let b = self.pop();
                let a = self.pop();
                self.push(if a != b { 1 } else { 0 });
            }
            LT => {
                let b = self.pop();
                let a = self.pop();
                self.push(if a < b { 1 } else { 0 });
            }
            GT => {
                let b = self.pop();
                let a = self.pop();
                self.push(if a > b { 1 } else { 0 });
            }
            LTE => {
                let b = self.pop();
                let a = self.pop();
                self.push(if a <= b { 1 } else { 0 });
            }
            GTE => {
                let b = self.pop();
                let a = self.pop();
                self.push(if a >= b { 1 } else { 0 });
            }
            ISZERO => {
                let a = self.pop();
                self.push(if a == 0 { 1 } else { 0 });
            }
            // SAT8 opcodes
            SAT8 => {
                let a = self.pop();
                self.push(sat8(a as i32) as i64);
            }
            SAT8_ADD => {
                let b = self.pop() as i32;
                let a = self.pop() as i32;
                self.push(sat8(a + b) as i64);
            }
            SAT8_SUB => {
                let b = self.pop() as i32;
                let a = self.pop() as i32;
                self.push(sat8(a - b) as i64);
            }
            SAT8_MUL => {
                let b = self.pop() as i32;
                let a = self.pop() as i32;
                self.push(sat8(a * b) as i64);
            }
            SAT8_NEG => {
                let a = self.pop() as i32;
                self.push(sat8(-a) as i64);
            }
            SAT8_CHECK => {
                let hi = self.pop() as i32;
                let lo = self.pop() as i32;
                let val = self.pop() as i32;
                let pass = val >= lo && val <= hi;
                self.push(if pass { 1 } else { 0 });
            }
            SAT8_CHECK_M => {
                let hi = self.pop() as i32;
                let lo = self.pop() as i32;
                let val = self.pop() as i32;
                let pass = val >= lo && val <= hi;
                self.push(if pass { 1 } else { 0 });
                if !pass && self.bit_index < 32 {
                    self.error_mask |= 1 << self.bit_index;
                }
                self.bit_index += 1;
            }
            SAT8_ERRMASK => {
                self.push(self.error_mask as i64);
                self.error_mask = 0;
                self.bit_index = 0;
            }
            // GPU-native Eisenstein opcodes
            EIS_NORM => {
                let b = self.pop() as i32;
                let a = self.pop() as i32;
                self.push(eis_norm(a, b));
            }
            EIS_IN_DISK => {
                let r_sq = self.pop();
                let cb = self.pop() as i32;
                let ca = self.pop() as i32;
                let pb = self.pop() as i32;
                let pa = self.pop() as i32;
                self.push(if eis_in_disk(pa, pb, ca, cb, r_sq) { 1 } else { 0 });
            }
            EIS_TERNARY => {
                let outer_r_sq = self.pop();
                let inner_r_sq = self.pop();
                let cb = self.pop() as i32;
                let ca = self.pop() as i32;
                let pb = self.pop() as i32;
                let pa = self.pop() as i32;
                let norm = eis_norm(pa - ca, pb - cb);
                let result = if norm <= inner_r_sq { 1 }
                             else if norm <= outer_r_sq { 0 }
                             else { -1 };
                self.push(result);
            }
            // Sensor reading (simulated)
            SENSOR_READ => {
                let idx = self.next_byte() as usize;
                if idx < 12 {
                    self.push(self.sensors[idx]);
                } else {
                    self.push(0);
                }
            }
            HALT => {
                self.halted = true;
            }
            _ => {
                // Unknown opcode — halt
                self.halted = true;
            }
        }

        !self.halted
    }

    /// Run until halted or max cycles reached.
    pub fn run(&mut self, max_cycles: u32) {
        while self.cycles < max_cycles && self.step() {}
    }

    /// Get the current error mask
    pub fn error_mask(&self) -> u32 {
        self.error_mask
    }

    /// Get the top of stack
    pub fn tos(&self) -> i64 {
        self.peek(0)
    }

    /// Check if halted
    pub fn is_halted(&self) -> bool {
        self.halted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_program(ops: &[u8]) -> FluxVM {
        FluxVM::new(ops.to_vec())
    }

    #[test]
    fn test_push_add() {
        // PUSH 3, PUSH 4, ADD, HALT
        let mut vm = make_program(&[
            PUSH, 3, 0, 0, 0,
            PUSH, 4, 0, 0, 0,
            ADD,
            HALT,
        ]);
        vm.run(100);
        assert_eq!(vm.tos(), 7);
    }

    #[test]
    fn test_sat8_add() {
        // PUSH 100, PUSH 100, SAT8_ADD, HALT
        let mut vm = make_program(&[
            PUSH, 100, 0, 0, 0,
            PUSH, 100, 0, 0, 0,
            SAT8_ADD,
            HALT,
        ]);
        vm.run(100);
        assert_eq!(vm.tos(), 127); // saturated
    }

    #[test]
    fn test_sat8_check_pass() {
        // PUSH 5, PUSH 0, PUSH 10, SAT8_CHECK → 5 in [0,10] = pass
        let mut vm = make_program(&[
            PUSH, 5, 0, 0, 0,   // value
            PUSH, 0, 0, 0, 0,   // lo
            PUSH, 10, 0, 0, 0,  // hi
            SAT8_CHECK,
            HALT,
        ]);
        vm.run(100);
        assert_eq!(vm.tos(), 1);
    }

    #[test]
    fn test_sat8_check_fail() {
        // PUSH 20, PUSH 0, PUSH 10, SAT8_CHECK → 20 in [0,10] = fail
        let mut vm = make_program(&[
            PUSH, 20, 0, 0, 0,
            PUSH, 0, 0, 0, 0,
            PUSH, 10, 0, 0, 0,
            SAT8_CHECK,
            HALT,
        ]);
        vm.run(100);
        assert_eq!(vm.tos(), 0);
    }

    #[test]
    fn test_eis_norm() {
        // PUSH 1, PUSH 0, EIS_NORM → norm(1,0) = 1
        let mut vm = make_program(&[
            PUSH, 1, 0, 0, 0,
            PUSH, 0, 0, 0, 0,
            EIS_NORM,
            HALT,
        ]);
        vm.run(100);
        assert_eq!(vm.tos(), 1);
    }

    #[test]
    fn test_eis_in_disk() {
        // Check (1,0) in disk centered at (0,0) with radius²=4
        // PUSH 1 (pa), PUSH 0 (pb), PUSH 0 (ca), PUSH 0 (cb), PUSH 4 (r²), EIS_IN_DISK
        let mut vm = make_program(&[
            PUSH, 1, 0, 0, 0,
            PUSH, 0, 0, 0, 0,
            PUSH, 0, 0, 0, 0,
            PUSH, 0, 0, 0, 0,
            PUSH, 4, 0, 0, 0,
            EIS_IN_DISK,
            HALT,
        ]);
        vm.run(100);
        assert_eq!(vm.tos(), 1); // (1,0) has norm 1, ≤ 4, inside
    }

    #[test]
    fn test_eis_ternary() {
        // (3,0) relative to center (0,0): norm = 9
        // inner_r_sq = 4, outer_r_sq = 25
        // 4 < 9 ≤ 25 → boundary zone → 0
        let mut vm = make_program(&[
            PUSH, 3, 0, 0, 0,   // pa
            PUSH, 0, 0, 0, 0,   // pb
            PUSH, 0, 0, 0, 0,   // ca
            PUSH, 0, 0, 0, 0,   // cb
            PUSH, 4, 0, 0, 0,   // inner_r²
            PUSH, 25, 0, 0, 0,  // outer_r²
            EIS_TERNARY,
            HALT,
        ]);
        vm.run(100);
        assert_eq!(vm.tos(), 0); // boundary zone
    }

    #[test]
    fn test_error_mask() {
        // Two constraint checks: one pass, one fail
        let mut vm = make_program(&[
            // Check 1: 5 in [0,10] = PASS
            PUSH, 5, 0, 0, 0,
            PUSH, 0, 0, 0, 0,
            PUSH, 10, 0, 0, 0,
            SAT8_CHECK_M,
            // Check 2: 20 in [0,10] = FAIL (bit 1)
            PUSH, 20, 0, 0, 0,
            PUSH, 0, 0, 0, 0,
            PUSH, 10, 0, 0, 0,
            SAT8_CHECK_M,
            // Read error mask
            SAT8_ERRMASK,
            HALT,
        ]);
        vm.run(100);
        assert_eq!(vm.tos(), 2); // bit 1 set (0-indexed: second check failed)
    }

    #[test]
    fn test_sensor_read() {
        let mut vm = make_program(&[
            SENSOR_READ, 0,  // read sensor 0
            HALT,
        ]);
        vm.load_sensors(&[42, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        vm.run(100);
        assert_eq!(vm.tos(), 42);
    }

    #[test]
    fn test_wcet() {
        // Simple program: measure cycles
        let mut vm = make_program(&[
            PUSH, 1, 0, 0, 0,
            PUSH, 2, 0, 0, 0,
            ADD,
            HALT,
        ]);
        vm.run(100);
        assert!(vm.cycles > 0);
        assert!(vm.cycles <= 10); // 4 ops
    }
}
