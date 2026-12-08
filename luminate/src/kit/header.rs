//! [`Luminate::header`].

use crate::Element;
use crate::kit::Luminate;
use crate::widget::header::Header;

impl Luminate {
    /// A collapsible header holding `children`, on the kit's engine, with
    /// every metric (collapsed size, toggle-header size, icon size, padding,
    /// and the spacing of the axis it ends up with) from the header tokens
    /// and paint from the theme's `header::Catalog`. Every builder method
    /// called on it afterwards overrides its token.
    #[must_use]
    pub fn header<'a, M: 'a>(
        &self,
        children: impl IntoIterator<Item = impl Into<Element<'a, M>>>,
    ) -> Header<'a, M> {
        let tokens = self.theme.header;

        Header::with_children(children.into_iter().map(Into::into))
            .motion(self.motion.clone())
            .collapsed_size(tokens.collapsed_size)
            .header_size(tokens.header_size)
            .icon_size(tokens.icon_size)
            .padding(tokens.padding)
            .axis_spacing(tokens.column_spacing, tokens.row_spacing)
    }
}
