use std::sync::atomic::Ordering as Ao;
use std::sync::atomic::AtomicU32;
use std::marker::PhantomData;
use std::ops::Deref;
use std::hash::*;


// Based on https://docs.rs/hyperloglogplus/0.4.1/hyperloglogplus/struct.HyperLogLogPF.html.
pub struct AtomicHllPf<H: ?Sized, B, C, const PREC: u8> {
    gen_hasher:    B,
    buf_registers: C,
    
    _referred:     PhantomData<H>,
}

impl<'regs, H, B, C, const PREC: u8> AtomicHllPf<H, B, C, PREC>
where
    H: Hash + ?Sized,
    B: BuildHasher,
    C: Deref<Target=[AtomicU32]> + 'regs,
{
    const REGISTERS:  usize = 1_usize << PREC;
    const REG_BITS:   usize = 5;
    const WORD_REGS:  usize = 32 / Self::REG_BITS;
    const REGS_WORDS: usize = (Self::REGISTERS - 1) / Self::WORD_REGS + 1;
    
    const STORE_BYTES: usize = 4 + 4 + Self::REGS_WORDS * 4;
    
    const MAGIC_FP: u32 = 0xD5106106u32.swap_bytes();
    const REGISTERS_U32: u32 = Self::REGISTERS as u32;
    
    
    pub fn new(gen_hasher: B, buf_registers: C) -> Self {
        Self { gen_hasher, buf_registers, _referred: PhantomData }
    }
    
    fn borrow_word_of(&self, reg_index: usize) -> (&AtomicU32, usize) {
        let buffers: &[AtomicU32] = self.buf_registers.deref();
        (
            &buffers[reg_index / Self::WORD_REGS + 1],
            (reg_index % Self::WORD_REGS) * Self::REG_BITS
        )
    }
    
    fn fetch_max(&self, reg_index: usize, mut val: u32) -> u32 {
        let (word, lowest_bit) = self.borrow_word_of(reg_index);
        let mask = const { (1u32 << Self::REG_BITS) - 1 } << lowest_bit;
        val <<= lowest_bit;
        
        (word.update(
            Ao::AcqRel,
            Ao::Acquire,
            |full_word| {
                (full_word & mask).max(val) | (full_word & !mask)
            }
        ) & mask) >> lowest_bit
    }
    
    fn tag(&self, hash: u32) {
        let reg_index = (hash >> (32 - PREC)) as usize;
        let zeros = 1 + hash.trailing_zeros().min(30);
        if self.fetch_max(reg_index, zeros) == 0 {
            let buffers: &[AtomicU32] = self.buf_registers.deref();
            buffers[0].fetch_sub(1, Ao::Release);
        }
    }
    
    pub fn track(&self, value: &H) {
        let mut hasher = self.gen_hasher.build_hasher();
        value.hash(&mut hasher);
        self.tag(hasher.finish() as u32);
    }
    
    pub fn estimate(&self) -> (f64, f64) {
        let buffers: &[AtomicU32] = self.buf_registers.deref();
        let (bz, bw) = buffers.split_first().unwrap();
        
        let zeros = bz.load(Ao::Acquire);
        let mut raw = 0.0f64;
        let mut regs = Self::REGISTERS;
        let mask = (1u32 << Self::REG_BITS) - 1;
        
        'outer: for word in bw {
            let mut word = word.load(Ao::Acquire);
            
            for _ in 0..Self::WORD_REGS {
                let reg = word & mask;
                word >>= Self::REG_BITS;
                
                raw += 2f64.powi(reg as i32).recip();
                
                regs -= 1;
                if regs == 0 { break 'outer; }
            }
        }
        
        self.answer(raw, zeros)
    }
    
    fn answer(&self, raw: f64, zeros: u32) -> (f64, f64) {
        let count = const { Self::REGISTERS as f64 };
        let giga = const { (1u64 << 32) as f64 };
        
        if raw <= count * 2.5 && zeros != 0 {  // Small range.
            return (count * (count / zeros as f64).ln(), raw);
        }
        if raw > giga / 30.0 {  // Large range.
            return (-giga * (-raw/giga).ln_1p(), raw);
        }
        
        let alpha = 0.7213f64 / (1.0 + 1.079 / Self::REGISTERS as f64);
        let regsq = (Self::REGISTERS * Self::REGISTERS) as f64;
        (alpha * regsq / raw, raw)
    }
}

impl<'regs, H: Hash + ?Sized, B: BuildHasher, const PREC: u8> AtomicHllPf<
    H,
    B,
    mmap_io::atomic::AtomicSliceView<'regs, AtomicU32>,
    PREC
> {
    pub fn in_file(
        gen_hasher: B,
        path: impl AsRef<std::path::Path> + Copy,
        buffer: &'regs mut Option<mmap_io::MemoryMappedFile>,
    ) -> Self {
        let size = Self::STORE_BYTES;
        let file = if path.as_ref().exists() {
            let file = mmap_io::MemoryMappedFile::open_rw(path)
                .expect("failed to mmap old HyperLogLog backing file");
            
            assert_eq!(
                file.len(),
                size as u64,
                "bad data (length) of HyperLogLog backing file {}",
                path.as_ref().display()
            );
            assert_eq!(
                file.atomic_u32(0).unwrap().load(Ao::Acquire),
                Self::MAGIC_FP,
                "bad data (magic) of HyperLogLog backing file {}",
                path.as_ref().display()
            );
            file
        } else {
            let file = mmap_io::MemoryMappedFile::create_rw(path, size as u64)
                .expect("failed to mmap new HyperLogLog backing file");
            file.atomic_u32(4).unwrap().store(Self::REGISTERS_U32, Ao::Relaxed);
            file.atomic_u32(0).unwrap().store(Self::MAGIC_FP, Ao::Release);
            file
        };
        
        _ = file.advise(0, size as u64, mmap_io::advise::MmapAdvice::Random);
        let file_ref = buffer.insert(file);
        let buf_registers = file_ref.atomic_u32_slice(4, 1 + Self::REGS_WORDS)
                                    .unwrap();
        
        let zeros_claimed = buf_registers[0].load(Ao::Relaxed);
        assert!(
            zeros_claimed <= Self::REGISTERS as u32,
            "bad data (zeros count {} > {}) of HyperLogLog backing file {}",
            zeros_claimed, Self::REGISTERS, path.as_ref().display()
        );
        
        Self::new(gen_hasher, buf_registers)
    }
}


fn main() {
    let mut mapping = None;
    let hll: AtomicHllPf::<_, _, _, 11> = AtomicHllPf::in_file(
        BuildHasherDefault::<DefaultHasher>::new(),
        "./hll5.bin",
        &mut mapping,
    );
    
    println!("{:?}", hll.estimate());
    hll.track(&"arc");
    println!("{:?}", hll.estimate());
    
    for (i, word) in std::fs::read_to_string(
        "./src/main.rs"
    ).unwrap().split_whitespace().enumerate() {
        hll.track(&word);
        
        if i % 256 == 255 {
            println!("{} words added: {:?}", i + 1, hll.estimate());
        }
    }
    println!("Total: {:?}", hll.estimate());
}

