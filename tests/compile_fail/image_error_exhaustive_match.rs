// expect: non-exhaustive patterns
// expect-code: E0004
use fgf::maps::ImageError;

pub fn probe(err: ImageError) -> usize {
    match err {
        ImageError::WrongCount { actual, .. } => actual,
        ImageError::InvalidRelation { level } => level,
    }
}
