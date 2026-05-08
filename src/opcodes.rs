//! FLUX VM opcodes — extends Oracle1's 50-opcode ISA with GPU-native opcodes.

// === Oracle1's Base ISA (50 opcodes) ===
pub const NOP:     u8 = 0x00;
pub const PUSH:    u8 = 0x01;
pub const POP:     u8 = 0x02;
pub const DUP:     u8 = 0x03;
pub const SWAP:    u8 = 0x04;
pub const OVER:    u8 = 0x05;
pub const ROT:     u8 = 0x06;
pub const CLEAR:   u8 = 0x07;
pub const PEEK:    u8 = 0x08;
pub const DEPTH:   u8 = 0x09;

// Arithmetic
pub const ADD:     u8 = 0x0A;
pub const SUB:     u8 = 0x0B;
pub const MUL:     u8 = 0x0C;
pub const DIV:     u8 = 0x0D;
pub const MOD:     u8 = 0x0E;
pub const EXP:     u8 = 0x0F;
pub const NEG:     u8 = 0x10;
pub const INC:     u8 = 0x11;
pub const DEC:     u8 = 0x12;
pub const ABS:     u8 = 0x13;

// Comparison
pub const EQ:      u8 = 0x14;
pub const NEQ:     u8 = 0x15;
pub const LT:      u8 = 0x16;
pub const GT:      u8 = 0x17;
pub const LTE:     u8 = 0x18;
pub const GTE:     u8 = 0x19;
pub const ISZERO:  u8 = 0x1A;

// SAT8 extension (Oracle1's saturation opcodes)
pub const SAT8:       u8 = 0x30;
pub const SAT8_ADD:   u8 = 0x31;
pub const SAT8_SUB:   u8 = 0x32;
pub const SAT8_MUL:   u8 = 0x33;
pub const SAT8_NEG:   u8 = 0x34;
pub const SAT8_CHECK: u8 = 0x35;
pub const SAT8_CHECK_M: u8 = 0x36;
pub const SAT8_ERRMASK: u8 = 0x37;

// === GPU-Native Extensions (Forgemaster) ===

/// Push Eisenstein norm(a, b) = a² - ab + b²
/// Stack: [a, b] → [norm]
pub const EIS_NORM:   u8 = 0x40;

/// Check if point (pa, pb) is within hex disk (center ca, cb, radius r).
/// Stack: [pa, pb, ca, cb, r] → [1/0]
pub const EIS_IN_DISK: u8 = 0x41;

/// Map Eisenstein position to ternary {-1, 0, +1}.
/// Stack: [pa, pb, ca, cb, inner_r, outer_r] → [-1/0/+1]
pub const EIS_TERNARY: u8 = 0x42;

/// Push a marine sensor reading (simulated) onto stack.
/// Operand: sensor index (0-11)
/// Stack: [] → [value]
pub const SENSOR_READ: u8 = 0x50;

/// Check multiple constraints simultaneously.
/// Operand: mask of which constraints to check
/// Accumulates into error mask.
pub const BATCH_CHECK: u8 = 0x51;

/// Halt execution and return error mask.
pub const HALT:        u8 = 0xFF;

/// INT8 saturation: clamp to [-127, 127]
/// Preserves negation symmetry (proven in Coq)
pub fn sat8(v: i32) -> i32 {
    if v > 127 { 127 }
    else if v < -127 { -127 }
    else { v }
}

/// Eisenstein norm: a² - ab + b²
pub fn eis_norm(a: i32, b: i32) -> i64 {
    let a = a as i64;
    let b = b as i64;
    a * a - a * b + b * b
}

/// Check if (pa, pb) is within hex disk centered at (ca, cb) with squared radius r_sq
pub fn eis_in_disk(pa: i32, pb: i32, ca: i32, cb: i32, r_sq: i64) -> bool {
    let da = pa as i64 - ca as i64;
    let db = pb as i64 - cb as i64;
    let norm = da * da - da * db + db * db;
    norm <= r_sq
}
