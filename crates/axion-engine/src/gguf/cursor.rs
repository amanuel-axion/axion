use crate::error::{EngineError, EngineResult};
use crate::gguf::types::GgufValueType;

#[derive(Debug, Clone)]
pub enum MetaValue {
    U64(u64),
    F32(f32),
    Str(String),
    Other,
}

pub struct Cursor<'a> {
    data: &'a [u8],
    pub pos: usize,
}

impl<'a> Cursor<'a> {
    pub const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn read_bytes(&mut self, len: usize) -> EngineResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(EngineError::Overflow("cursor read offset"))?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(EngineError::UnexpectedEof)?;
        self.pos = end;
        Ok(slice)
    }

    pub fn read_array<const N: usize>(&mut self) -> EngineResult<[u8; N]> {
        let bytes = self.read_bytes(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(bytes);
        Ok(out)
    }

    pub fn read_u8(&mut self) -> EngineResult<u8> {
        Ok(self.read_array::<1>()?[0])
    }

    pub fn read_u16(&mut self) -> EngineResult<u16> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    pub fn read_u32(&mut self) -> EngineResult<u32> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    pub fn read_f32(&mut self) -> EngineResult<f32> {
        Ok(f32::from_le_bytes(self.read_array::<4>()?))
    }

    pub fn read_u64(&mut self) -> EngineResult<u64> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    pub fn read_usize(&mut self, ctx: &'static str) -> EngineResult<usize> {
        let v = self.read_u64()?;
        usize::try_from(v).map_err(|_| EngineError::Overflow(ctx))
    }

    pub fn read_string(&mut self) -> EngineResult<String> {
        let len = self.read_usize("string length")?;
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    pub fn skip_value(&mut self, vtype: GgufValueType) -> EngineResult<()> {
        match vtype {
            GgufValueType::Uint8 | GgufValueType::Int8 | GgufValueType::Bool => {
                let _ = self.read_u8()?;
            }
            GgufValueType::Uint16 | GgufValueType::Int16 => {
                let _ = self.read_u16()?;
            }
            GgufValueType::Uint32 | GgufValueType::Int32 | GgufValueType::Float32 => {
                let _ = self.read_u32()?;
            }
            GgufValueType::String => {
                let len = self.read_usize("skip string length")?;
                let _ = self.read_bytes(len)?;
            }
            GgufValueType::Array => {
                let elem_type = GgufValueType::from_u32(self.read_u32()?)?;
                let count = self.read_u64()?;
                for _ in 0..count {
                    self.skip_value(elem_type)?;
                }
            }
            GgufValueType::Uint64 | GgufValueType::Int64 | GgufValueType::Float64 => {
                let _ = self.read_u64()?;
            }
        }
        Ok(())
    }

    pub fn read_value(&mut self, vtype: GgufValueType) -> EngineResult<MetaValue> {
        match vtype {
            GgufValueType::Uint8 => Ok(MetaValue::U64(u64::from(self.read_u8()?))),
            GgufValueType::Int8 => Ok(MetaValue::U64(self.read_u8()?.cast_signed() as u64)),
            GgufValueType::Uint16 => Ok(MetaValue::U64(u64::from(self.read_u16()?))),
            GgufValueType::Int16 => Ok(MetaValue::U64(self.read_u16()?.cast_signed() as u64)),
            GgufValueType::Uint32 => Ok(MetaValue::U64(u64::from(self.read_u32()?))),
            GgufValueType::Int32 => Ok(MetaValue::U64(self.read_u32()?.cast_signed() as u64)),
            GgufValueType::Float32 => Ok(MetaValue::F32(self.read_f32()?)),
            GgufValueType::Bool | GgufValueType::Array | GgufValueType::Float64 => {
                self.skip_value(vtype)?;
                Ok(MetaValue::Other)
            }
            GgufValueType::String => Ok(MetaValue::Str(self.read_string()?)),
            GgufValueType::Uint64 | GgufValueType::Int64 => Ok(MetaValue::U64(self.read_u64()?)),
        }
    }
}
