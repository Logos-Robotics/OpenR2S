from r2s_visual_observations import (
    dic_patch_track,
    ray_plane_project,
    planar_surface_strain,
    pose_from_markers,
    prismatic_axis_fit,
)
from r2s_visual_inverse import (
    constitutive_work_fit,
    modal_frequency_response,
    beam_modulus,
    relaxation_fit,
    pendulum_gravity_fit,
)
from r2s_visual_media import (
    drape_silhouette,
    fluid_viscosity_fit,
    sphere_terminal_viscosity,
    repose_profile,
    local_identifiability,
)
from r2s_visual_models import (
    rank_simulation_candidates,
    shear_wave_modulus,
    oscillatory_moduli,
    cantilever_bending_fit,
)

VISUAL_OPS = {handler.__name__: handler for handler in (
    dic_patch_track,
    ray_plane_project,
    planar_surface_strain,
    pose_from_markers,
    prismatic_axis_fit,
    constitutive_work_fit,
    modal_frequency_response,
    beam_modulus,
    relaxation_fit,
    pendulum_gravity_fit,
    drape_silhouette,
    fluid_viscosity_fit,
    sphere_terminal_viscosity,
    repose_profile,
    local_identifiability,
    rank_simulation_candidates,
    shear_wave_modulus,
    oscillatory_moduli,
    cantilever_bending_fit,
)}
