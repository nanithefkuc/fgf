// expect-rejection
use fgf::extension::ExtensionField;
struct Custom;
impl ExtensionField<2> for Custom {}
