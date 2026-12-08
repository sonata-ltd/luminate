//! [`Luminate::sidebar`].

use crate::Element;
use crate::kit::Luminate;
use crate::widget::sidebar::Sidebar;

impl Luminate {
    /// A collapsible sidebar holding `children`, on the kit's engine, with
    /// every metric (collapsed size, header size, icon size, padding, and
    /// the spacing of the axis it ends up with) from the sidebar tokens and
    /// the colours from the theme's `sidebar::Catalog`. Every builder method
    /// called on it afterwards overrides its token.
    #[must_use]
    pub fn sidebar<'a, M: 'a>(
        &self,
        children: impl IntoIterator<Item = impl Into<Element<'a, M>>>,
    ) -> Sidebar<'a, M> {
        let tokens = self.theme.sidebar;

        Sidebar::with_children(children.into_iter().map(Into::into))
            .motion(self.motion.clone())
            .collapsed_size(tokens.collapsed_size)
            .header_size(tokens.header_size)
            .icon_size(tokens.icon_size)
            .padding(tokens.padding)
            .axis_spacing(tokens.column_spacing, tokens.row_spacing)
    }
}
