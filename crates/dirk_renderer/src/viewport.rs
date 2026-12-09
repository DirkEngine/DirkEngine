use std::collections::HashMap;

use ash::vk;
use dirk_player::PlayerId;
use dirk_universe::{Entity, WorldId};
use gpu_allocator::MemoryLocation;

use crate::{
    Result,
    frame_graph::{ImportedTexture, TextureStateDesc},
    resources::{
        device::RenderDevice,
        image::{Image, ImageCreateInfo},
        sync::TimelineSemaphore,
    },
};

#[derive(Clone, Copy)]
pub(crate) struct TextureState {
    layout: vk::ImageLayout,
    stage: vk::PipelineStageFlags2,
    access: vk::AccessFlags2,
}

impl From<TextureState> for TextureStateDesc {
    fn from(state: TextureState) -> Self {
        Self {
            layout: state.layout,
            stage: state.stage,
            access: state.access,
        }
    }
}

pub(crate) struct Viewport {
    player: PlayerId,
    pub camera: Option<Entity>,
    pub world: Option<WorldId>,
    settings: ViewportSettings,
    output: Image,
    output_state: TextureState,
    render_semaphore: TimelineSemaphore,
    last_render_value: u64,
    output_has_rendered: bool,
}

impl Viewport {
    pub fn new(
        device: &RenderDevice,
        player: PlayerId,
        settings: ViewportSettings,
    ) -> Result<Self> {
        let settings = settings.clamped();

        Ok(Self {
            player,
            camera: None,
            world: None,
            settings,
            output: Self::create_output(device, &settings)?,
            output_state: Viewport::undefined_state(),
            render_semaphore: TimelineSemaphore::create(device, 0)?,
            last_render_value: 0,
            output_has_rendered: false,
        })
    }

    pub fn player(&self) -> PlayerId {
        self.player
    }
    pub fn settings(&self) -> &ViewportSettings {
        &self.settings
    }

    #[cfg_attr(
        not(feature = "editor"),
        expect(dead_code, reason = "Only the editor samples the viewport's output.")
    )]
    pub fn output_view(&self) -> vk::ImageView {
        self.output.view()
    }
    /// Renders this viewport from `camera`, which lives in `world`.
    pub fn bind_camera(&mut self, camera: Entity, world: Option<WorldId>) {
        self.camera = Some(camera);
        self.world = world;
    }
    pub fn is_renderable(&self) -> bool {
        self.world.is_some() && self.camera.is_some()
    }
    pub fn has_rendered(&self) -> bool {
        self.output_has_rendered
    }

    pub fn resize(&mut self, device: &RenderDevice, extent: vk::Extent2D) -> Result<()> {
        self.reconfigure(
            device,
            ViewportSettings {
                extent,
                ..self.settings
            },
        )
    }
    pub fn reconfigure(&mut self, device: &RenderDevice, settings: ViewportSettings) -> Result<()> {
        let settings = settings.clamped();
        if self.settings == settings {
            return Ok(());
        }

        self.settings = settings;
        self.output = Self::create_output(device, &self.settings)?;
        self.output_state = Self::undefined_state();
        self.output_has_rendered = false;
        Ok(())
    }

    pub fn import(&self) -> ImportedTexture {
        ImportedTexture {
            image: self.output.image(),
            view: self.output.view(),
            aspect_flags: self.output.aspect_flags(),
            initial_state: self.output_state.into(),
            final_state: Self::shader_read_state().into(),
        }
    }

    #[cfg(not(feature = "editor"))]
    pub fn import_after_render(&self) -> ImportedTexture {
        let mut import = self.import();
        import.initial_state = Self::shader_read_state().into();
        import
    }

    pub fn next_render_value(&self) -> u64 {
        self.last_render_value + 1
    }

    pub fn render_semaphore(&self) -> vk::Semaphore {
        self.render_semaphore.raw()
    }

    pub fn mark_render_submitted(&mut self, value: u64) {
        self.last_render_value = value;
        self.output_state = Self::shader_read_state();
        self.output_has_rendered = true;
    }

    fn undefined_state() -> TextureState {
        TextureState {
            layout: vk::ImageLayout::UNDEFINED,
            stage: vk::PipelineStageFlags2::TOP_OF_PIPE,
            access: vk::AccessFlags2::empty(),
        }
    }

    fn shader_read_state() -> TextureState {
        TextureState {
            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            stage: vk::PipelineStageFlags2::FRAGMENT_SHADER,
            access: vk::AccessFlags2::SHADER_READ,
        }
    }

    fn create_output(device: &RenderDevice, settings: &ViewportSettings) -> Result<Image> {
        Image::create_image(
            device,
            &ImageCreateInfo {
                size: settings.extent,
                format: settings.format,
                tiling: vk::ImageTiling::OPTIMAL,
                usage: vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC,
                location: MemoryLocation::GpuOnly,
                mip_levels: 1,
                num_samples: vk::SampleCountFlags::TYPE_1,
                aspect_flags: vk::ImageAspectFlags::COLOR,
            },
        )
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct ViewportSettings {
    pub extent: vk::Extent2D,
    pub format: vk::Format,
    pub clear_color: [f32; 4],
    pub fov_y_radians: f32,
    pub near: f32,
    pub far: f32,
}

impl ViewportSettings {
    pub(crate) fn new(extent: vk::Extent2D, format: vk::Format) -> Self {
        Self {
            extent,
            format,
            clear_color: [0.0, 0.0, 0.0, 1.0],
            fov_y_radians: 45_f32.to_radians(),
            near: 0.1,
            far: 100_000.0,
        }
    }

    fn clamped(self) -> Self {
        Self {
            extent: vk::Extent2D {
                width: self.extent.width.max(1),
                height: self.extent.height.max(1),
            },
            ..self
        }
    }
}

/// Cameras bound to players whose viewport doesn't exist yet.
///
/// A camera can reach the renderer before its player's `PlayerSpawned`
/// event does. The renderer remembers it here and binds it when it creates
/// the player's viewport.
#[derive(Default)]
pub(crate) struct PendingCameras(HashMap<PlayerId, Entity>);

impl PendingCameras {
    /// Remembers `camera` for `player`, replacing the camera remembered
    /// for it before.
    pub fn remember(&mut self, player: PlayerId, camera: Entity) {
        self.0.insert(player, camera);
    }
    /// Takes the camera remembered for `player`, to bind to the viewport
    /// just created for it.
    pub fn take(&mut self, player: PlayerId) -> Option<Entity> {
        self.0.remove(&player)
    }
    /// Forgets the camera remembered for `player`, once it despawns.
    pub fn forget_player(&mut self, player: PlayerId) {
        self.0.remove(&player);
    }
    /// Forgets `camera` for every player it is remembered for, once its
    /// binding is cleared.
    pub fn forget_camera(&mut self, camera: Entity) {
        self.0.retain(|_, pending| *pending != camera);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_camera_bound_before_its_viewport_exists_binds_when_the_viewport_is_created() {
        let player = PlayerId::default();
        let camera = Entity::default() + 1;
        let mut pending = PendingCameras::default();

        pending.remember(player, camera);

        assert_eq!(pending.take(player), Some(camera));
        assert_eq!(pending.take(player), None);
    }

    #[test]
    fn a_pending_camera_is_forgotten_when_its_player_despawns_or_its_binding_clears() {
        let first = PlayerId::default();
        let second = first + 1;
        let camera = Entity::default() + 1;
        let mut pending = PendingCameras::default();
        pending.remember(first, camera);
        pending.remember(second, camera);

        pending.forget_player(first);
        assert_eq!(pending.take(first), None);

        pending.forget_camera(camera);
        assert_eq!(pending.take(second), None);
    }
}
