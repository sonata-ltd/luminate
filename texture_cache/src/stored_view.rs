//! Two interpretations of one owned storage allocation. Rendering keeps
//! the original format; exact sampling may read its native encoded bytes.
use iced_wgpu::wgpu;
use std::sync::{Arc, Weak};

#[derive(Clone, Debug)]
pub(crate) struct StoredView {
    render: Arc<wgpu::TextureView>,
    encoded: Option<Arc<wgpu::TextureView>>,
    area_class: Option<Arc<wgpu::TextureView>>,
    has_area_samples: bool,
}

/// A read capability, not a guessed property of a `TextureView`'s backing
/// format. Only `StoredView`'s owned factory creates encoded capabilities.
#[derive(Clone, Debug)]
pub(crate) struct ReadView {
    view: Arc<wgpu::TextureView>,
    encoded: bool,
    area_class: Option<Arc<wgpu::TextureView>>,
    has_area_samples: bool,
}

pub(crate) struct WeakStoredView {
    render: Weak<wgpu::TextureView>,
    encoded: Option<Weak<wgpu::TextureView>>,
}

impl WeakStoredView {
    pub(crate) fn is_alive(&self) -> bool {
        self.render.strong_count() > 0
            || self
                .encoded
                .as_ref()
                .is_some_and(|view| view.strong_count() > 0)
    }
}

impl StoredView {
    pub(crate) fn create(device: &wgpu::Device, descriptor: &wgpu::TextureDescriptor<'_>) -> Self {
        let raw = match descriptor.format {
            wgpu::TextureFormat::Rgba8UnormSrgb => Some(wgpu::TextureFormat::Rgba8Unorm),
            wgpu::TextureFormat::Bgra8UnormSrgb => Some(wgpu::TextureFormat::Bgra8Unorm),
            _ => None,
        };
        let mut formats = descriptor.view_formats.to_vec();
        if let Some(raw) = raw
            && !formats.contains(&raw)
        {
            formats.push(raw);
        }
        let mut descriptor = descriptor.clone();
        descriptor.view_formats = &formats;
        let texture = device.create_texture(&descriptor);
        let render = Arc::new(texture.create_view(&wgpu::TextureViewDescriptor::default()));
        let encoded = raw.map(|format| {
            Arc::new(texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("native encoded storage read"),
                format: Some(format),
                ..Default::default()
            }))
        });
        Self {
            render,
            encoded,
            area_class: None,
            has_area_samples: false,
        }
    }

    pub(crate) fn render(&self) -> &Arc<wgpu::TextureView> {
        &self.render
    }

    pub(crate) fn read(&self) -> ReadView {
        match &self.encoded {
            Some(view) => ReadView {
                view: view.clone(),
                encoded: true,
                area_class: self.area_class.clone(),
                has_area_samples: self.has_area_samples,
            },
            None => ReadView::decoded(self.render.clone()),
        }
    }

    pub(crate) fn with_area_class(mut self, class: Arc<wgpu::TextureView>) -> Self {
        self.area_class = Some(class);
        self
    }

    pub(crate) fn with_area_samples(mut self, has_area_samples: bool) -> Self {
        self.has_area_samples = has_area_samples;
        self
    }

    pub(crate) fn has_area_samples(&self) -> bool {
        self.has_area_samples
    }

    /// Diagnostics only. Cache reuse is governed by `read_in/frame`, not
    /// reference counts or pipeline bindings.
    pub(crate) fn downgrade(&self) -> WeakStoredView {
        WeakStoredView {
            render: Arc::downgrade(&self.render),
            encoded: self.encoded.as_ref().map(Arc::downgrade),
        }
    }
}

impl ReadView {
    /// Explicit legacy hardware-decoded input, also used as the independent
    /// shader reference. No attempt to create an unregistered alternate view.
    pub(crate) fn decoded(view: Arc<wgpu::TextureView>) -> Self {
        Self {
            view,
            encoded: false,
            area_class: None,
            has_area_samples: false,
        }
    }

    pub(crate) fn into_parts(self) -> (Arc<wgpu::TextureView>, bool) {
        (self.view, self.encoded)
    }

    pub(crate) fn area_class(&self) -> Option<Arc<wgpu::TextureView>> {
        self.area_class.clone()
    }

    pub(crate) fn has_area_samples(&self) -> bool {
        self.has_area_samples
    }
}
