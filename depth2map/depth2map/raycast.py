"""Ray casting against a triangle mesh with NVIDIA Warp, on the GPU or the CPU."""

import numpy as np
import torch
import warp as wp

wp.config.quiet = True


@wp.kernel(enable_backward=False)
def _cast(mesh: wp.uint64, origins: wp.array(dtype=wp.vec3), directions: wp.array(dtype=wp.vec3), max_distance: float,
          distances: wp.array(dtype=wp.float32)):
    i = wp.tid()
    query = wp.mesh_query_ray(mesh, origins[i], directions[i], max_distance)
    distances[i] = -1.0
    if query.result:
        distances[i] = query.t


class Mesh:
    def __init__(self, vertices: np.ndarray, faces: np.ndarray, device: str):
        self.device = device
        self._mesh = wp.Mesh(
            points=wp.array(vertices, dtype=wp.vec3, device=device),
            indices=wp.array(faces.reshape(-1), dtype=wp.int32, device=device),
        )
        wp.synchronize_device(device)

    @classmethod
    def wrap(cls, mesh: wp.Mesh, device: str) -> "Mesh":
        """Use a mesh that somebody else has loaded, such as the terrain of an Isaac Lab ray caster."""
        out = cls.__new__(cls)
        out.device, out._mesh = device, mesh
        return out

    def cast(self, origins: torch.Tensor, directions: torch.Tensor, max_distance: float = 30.0) -> torch.Tensor:
        """Distance along unit rays (..., 3), -1 where nothing is hit."""
        shape = origins.shape[:-1]
        origins, directions = (t.reshape(-1, 3).contiguous() for t in (origins, directions))
        distances = torch.empty(len(origins), device=origins.device)
        # Warp has a queue of its own on the GPU. Use the one of PyTorch, so that the rays are ready before they are cast.
        stream = wp.stream_from_torch(torch.device(self.device)) if origins.is_cuda else None
        wp.launch(
            _cast,
            dim=len(origins),
            inputs=[self._mesh.id, wp.from_torch(origins, dtype=wp.vec3), wp.from_torch(directions, dtype=wp.vec3),
                    max_distance],
            outputs=[wp.from_torch(distances)],
            device=self.device,
            stream=stream,
        )
        return distances.view(shape)

    def height(self, xy: torch.Tensor, top: float = 20.0) -> torch.Tensor:
        """Height of the highest surface at world points (..., 2)."""
        origins = torch.cat((xy, torch.full_like(xy[..., :1], top)), dim=-1)
        down = torch.zeros_like(origins)
        down[..., 2] = -1.0
        return top - self.cast(origins, down)
