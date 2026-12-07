"""验证真实纹饰投影的左右、上下方向和背面覆盖。"""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image
from pygltflib import GLTF2
from app.photo_surface import photo_surface,profile_mesh,apply_photo_texture,export_photo_model
from app.front_surface import FrontSurface
from app.catalog_mouths import Mouth, build_catalog_vessel
from app.catalog_texture import texture_catalog_mesh
from app.upload_surface import UPLOAD_MOUTH_CHART_WIDTH, find_opening, fit_opening, smooth_quick_mesh, upload_texture
from app.upload_body import _section_radii, round_upload_body
from app.upload_topology import _handle_holes, photo_lip, quick_handle_band, refine_upload_topology, visible_handle_holes


class PhotoSurfaceTests(unittest.TestCase):
    @staticmethod
    def fixture():
        pixels=np.zeros((240,160,3),dtype=np.uint8)
        mask=np.zeros((240,160),dtype=bool);mask[20:220,40:120]=True
        pixels[20:220,40:80]=[240,20,20]
        pixels[20:220,80:120]=[20,20,240]
        pixels[20:60,40:120]=[20,240,20]
        return Image.fromarray(pixels),mask

    def test_photo_direction_and_mirrored_back(self):
        image,mask=self.fixture()
        profile,atlas,metadata=photo_surface(image,mask,size=257)
        pixels=np.asarray(atlas)
        # u≈.92 是模型正面左侧，u≈.08 是正面右侧。
        self.assertGreater(int(pixels[128,235,0]),200)
        self.assertGreater(int(pixels[128,20,2]),200)
        self.assertGreater(int(pixels[10,0,1]),200)
        np.testing.assert_allclose(pixels[128,20].astype(float),pixels[128,108],atol=10)
        np.testing.assert_allclose(pixels[128,236].astype(float),pixels[128,148],atol=10)
        np.testing.assert_allclose(pixels[128,0].astype(float),pixels[128,128],atol=10)
        self.assertAlmostEqual(profile[0][1],0)
        self.assertAlmostEqual(profile[-1][1],30)
        self.assertEqual(metadata['coverage'],'symmetric-full')
        self.assertGreaterEqual(metadata['version'],2)

    def test_mesh_uv_matches_vessel_coordinates(self):
        image,mask=self.fixture();profile,atlas,_=photo_surface(image,mask,size=128)
        mesh=apply_photo_texture(profile_mesh(profile,32),atlas)
        uv=mesh.visual.uv
        front=(mesh.vertices[:,2]>4)&(abs(mesh.vertices[:,0])<.01)
        self.assertTrue(front.any())
        self.assertTrue(np.all((uv[front,0]<.01)|(uv[front,0]>.99)))
        self.assertTrue(np.allclose(uv[:,1],mesh.vertices[:,1]/30))
        self.assertTrue(np.isfinite(uv).all())

    def test_side_projection_avoids_dark_silhouette_edges(self):
        image, mask = self.fixture()
        pixels = np.array(image)
        pixels[:, 40:46] = 0
        pixels[:, 114:120] = 0
        _, atlas, _ = photo_surface(Image.fromarray(pixels), mask, size=257)
        projected = np.asarray(atlas)

        self.assertGreater(int(projected[128, 64, 2]), 200)
        self.assertGreater(int(projected[128, 192, 0]), 200)
        np.testing.assert_allclose(projected[64:220, 0], projected[64:220, -1], atol=3)

    def test_side_blend_preserves_photo_projection_away_from_seam(self):
        image, mask = self.fixture()
        pixels = np.array(image)
        for x in range(40, 120):
            pixels[20:220, x] = [35, (x - 40) * 3, 50]
        _, atlas, _ = photo_surface(Image.fromarray(pixels), mask, size=721)
        projected = np.asarray(atlas)

        for degrees in (0, 35, 55, 125, 145, 180):
            x = 79.5 + 39.5 * np.sin(np.radians(degrees))
            self.assertAlmostEqual(int(projected[360, degrees * 2, 1]), (x - 40) * 3, delta=3)
        self.assertGreater(int(projected[360, 192, 1]), int(projected[360, 168, 1]) + 3)
        self.assertLess(abs(int(projected[360, 181, 1]) - int(projected[360, 179, 1])), 5)

    def test_catalog_side_keeps_separate_texture_details(self):
        image, mask = self.fixture()
        pixels = np.array(image)
        pixels[20:220, 40:120] = np.where(
            np.arange(80)[None, :, None] % 8 < 4,
            np.array([20, 65, 130]),
            np.array([220, 230, 240]),
        )
        surface = FrontSurface(Image.fromarray(pixels), mask)
        profile = [[6, 0], [6, 30]]
        mesh = apply_photo_texture(profile_mesh(profile, 32), surface.atlas)
        original_uv = mesh.visual.uv.copy()
        textured = texture_catalog_mesh(mesh, surface, size=721)
        np.testing.assert_array_equal(textured.visual.uv, original_uv)
        atlas = np.asarray(textured.visual.material.baseColorTexture)
        # A continuous strip on the turn shows both colors with clear edges.
        flank = atlas[360, 145:215, 0]
        self.assertGreater(np.count_nonzero(flank < 40), 10)
        self.assertGreater(np.count_nonzero(flank > 195), 10)
        np.testing.assert_allclose(atlas[360, 0], atlas[360, 360], atol=4)

    def test_local_wrapped_atlas_avoids_wide_golden_fringe(self):
        mask = np.zeros((170, 480), dtype=bool)
        mask[12:158, 20:460] = True
        pixels = np.full((170, 480, 3), [208, 159, 18], np.uint8)
        pixels[18:152, 26:454] = [55, 78, 140]
        surface = FrontSurface(Image.fromarray(pixels), mask)
        mesh = profile_mesh([[surface.width / 2, y] for y in (0, 15, 30)], segments=96)
        wrapped = surface.texture(mesh)
        atlas = np.asarray(wrapped.visual.material.baseColorTexture)
        flank = atlas[256:768, 200:315].astype(int)
        self.assertGreater(np.mean(flank[..., 2] > flank[..., 0]), .99)
        uv = wrapped.visual.uv[wrapped.faces]
        self.assertLess(np.ptp(uv[..., 0], axis=1).max(), .5)

    def test_catalog_open_mouth_has_distinct_lip_and_deep_floor(self):
        image, mask = self.fixture()
        surface = FrontSurface(image, mask)
        mouth = Mouth(40, 119, 23, 58, 7)
        mesh = build_catalog_vessel(surface, mouth)
        self.assertTrue(mesh.is_watertight)
        x, y, z = mesh.vertices.T
        top = np.isclose(y, 30)
        radius = np.hypot(x, z)
        self.assertAlmostEqual(radius[top].min() * 2, 58 * 30 / 199, places=4)
        self.assertLess(y[np.isclose(radius, 0)].max(), 3)

        textured = texture_catalog_mesh(mesh, surface, size=361, mouth=mouth)
        atlas = np.asarray(textured.visual.material.baseColorTexture)
        strip = atlas[:, 541:]
        self.assertGreater(strip[2, 40].max(), strip[-3, 40].max() + 60)
        self.assertTrue((textured.visual.uv[:, 0] > 541 / atlas.shape[1]).any())

    def test_catalog_covered_mouth_keeps_its_top_surface(self):
        image, mask = self.fixture()
        mesh = build_catalog_vessel(FrontSurface(image, mask), Mouth(40, 119, 21))
        self.assertTrue(mesh.is_watertight)
        x, y, z = mesh.vertices.T
        self.assertAlmostEqual(y[np.isclose(np.hypot(x, z), 0)].max(), 30)

    def test_quick_cleanup_reduces_spikes_without_changing_topology(self):
        import trimesh
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=10)
        mesh.vertices[::19] *= 1.045
        result = smooth_quick_mesh(mesh)
        self.assertTrue(result.is_watertight)
        np.testing.assert_array_equal(result.faces, mesh.faces)
        self.assertLess(np.percentile(result.face_adjacency_angles, 95),
                        .8 * np.percentile(mesh.face_adjacency_angles, 95))
        self.assertLessEqual(np.max(np.linalg.norm(result.vertices - mesh.vertices, axis=1)), .401)

    def test_quick_rounding_corrects_near_round_body_and_keeps_flat_vessels(self):
        import trimesh

        image, mask = self.fixture()
        surface = FrontSurface(image, mask)
        radius = surface.width / 2
        body = profile_mesh([[radius, y] for y in np.linspace(0, 30, 40)], segments=96)
        body.vertices[:, 2] *= 1.22
        result = round_upload_body(body, surface)
        np.testing.assert_array_equal(result.faces, body.faces)
        np.testing.assert_array_equal(result.vertices[:, 1], body.vertices[:, 1])
        middle = (result.vertices[:, 1] > 8) & (result.vertices[:, 1] < 22)
        x, _, z = np.ptp(result.vertices[middle], axis=0)
        self.assertAlmostEqual(x, 2 * radius, delta=.1)
        self.assertLess(z / x, 1.09)

        body.vertices[:, 2] *= .5
        np.testing.assert_array_equal(round_upload_body(body, surface).vertices, body.vertices)
        square = trimesh.creation.box(extents=[2 * radius, 30, 2 * radius])
        square.apply_translation([0, 15, 0])
        np.testing.assert_array_equal(round_upload_body(square, surface).vertices, square.vertices)

    def test_fine_mouth_distinguishes_open_and_covered_geometry(self):
        image, mask = self.fixture()
        surface = FrontSurface(image, mask)
        closed = build_catalog_vessel(surface, Mouth(40, 119, 21))
        opened = build_catalog_vessel(surface, Mouth(40, 119, 23, 58, 7))
        self.assertIsNone(find_opening(closed))
        mouth = find_opening(opened)
        self.assertIsNotNone(mouth)
        self.assertLess(mouth.floor, 20)
        fitted = fit_opening(opened, surface, mouth)
        self.assertTrue(fitted.is_watertight)
        textured = upload_texture(fitted, surface, find_opening(fitted))
        atlas = textured.visual.material.baseColorTexture
        chart_start = 1 - UPLOAD_MOUTH_CHART_WIDTH / atlas.width
        centers = textured.triangles_center
        chart = textured.visual.uv[textured.faces].mean(axis=1)[:, 0] > chart_start
        self.assertTrue(chart[(centers[:, 1] > 18) & (textured.face_normals[:, 0] * centers[:, 0] < -1)].any())
        self.assertFalse(chart[(centers[:, 1] > 8) & (centers[:, 1] < 20)
                               & (textured.face_normals[:, 0] * centers[:, 0] > 3)].any())

    def test_upload_restores_visible_handles_and_respects_mouth_choice(self):
        from PIL import ImageDraw
        import trimesh

        silhouette = Image.new("1", (180, 226))
        pattern = ImageDraw.Draw(silhouette)
        pattern.ellipse((22, 61, 158, 216), fill=1)
        pattern.rectangle((73, 12, 107, 89), fill=1)
        for bounds in ((47, 40, 82, 80), (98, 40, 133, 80)):
            pattern.ellipse(bounds, fill=1)
        for bounds in ((54, 48, 72, 69), (108, 48, 126, 69)):
            pattern.ellipse(bounds, fill=0)
        surface = FrontSurface(Image.new("RGB", silhouette.size, "#c1b789"), np.array(silhouette))
        original = trimesh.creation.revolve(
            [[0, 0], [6, 0], [10, 9], [9, 17], [2.6, 23], [2.6, 30], [0, 30]], sections=64,
        )
        original.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
        original.fix_normals()
        holes = _handle_holes(surface, photo_lip(surface))
        self.assertEqual(len(holes), 2)

        built, mouth, status, source, count = refine_upload_topology(original, surface, "open")
        self.assertTrue(built.is_watertight)
        self.assertIsNotNone(mouth)
        self.assertEqual((status, source, count), ("open", "user", 2))
        self.assertEqual(visible_handle_holes(built, surface, holes), [True, True])
        closed, mouth, status, source, count = refine_upload_topology(built, surface, "covered")
        self.assertTrue(closed.is_watertight)
        self.assertIsNone(mouth)
        self.assertEqual((status, source, count), ("covered", "user", 2))

        # An extra bulge in the undocumented direction should be trimmed
        # without plugging the two holes visible in the photograph.
        band = quick_handle_band(surface)
        self.assertIsNotNone(band)
        level = (1 - np.mean(holes[0][0]) / (len(surface.mask) - 1)) * 30
        swollen = built.copy()
        swollen.vertices[:, 2] *= 1 + 1.0 * np.exp(-((swollen.vertices[:, 1] - level) / .8)**2)
        cleaned, _, _, _, restored = refine_upload_topology(swollen, surface, "open", handle_band=band)
        self.assertEqual(restored, 2)
        self.assertTrue(cleaned.is_watertight)
        directions = np.array([[0, 1], [0, -1]])
        before, _ = _section_radii(swollen, [level], directions)
        after, _ = _section_radii(cleaned, [level], directions)
        self.assertLess(after.max(), .82 * before.max())

    def test_glb_contains_texture_and_unlit_material(self):
        image,mask=self.fixture();profile,atlas,_=photo_surface(image,mask,size=128)
        mesh=apply_photo_texture(profile_mesh(profile,32),atlas)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'photo.glb';export_photo_model(mesh,path)
            gltf=GLTF2().load_binary(str(path))
            self.assertEqual(len(gltf.images),1)
            self.assertIn('KHR_materials_unlit',gltf.extensionsUsed)
            self.assertEqual(gltf.materials[0].pbrMetallicRoughness.baseColorFactor,[1,1,1,1])
            self.assertIsNotNone(gltf.materials[0].pbrMetallicRoughness.baseColorTexture)
            primitive=gltf.meshes[0].primitives[0]
            self.assertIsNotNone(primitive.attributes.TEXCOORD_0)
            self.assertIsNone(primitive.attributes.COLOR_0)

    def test_front_surface_preserves_an_asymmetric_spout_and_photo_mapping(self):
        mask = np.zeros((96, 104), dtype=bool)
        mask[8:90, 28:88] = True
        mask[24:38, 6:28] = True
        pixels = np.zeros((*mask.shape, 3), dtype=np.uint8)
        pixels[mask] = [20, 150, 40]
        pixels[24:38, 6:28] = [52, 62, 190]
        surface = FrontSurface(Image.fromarray(pixels), mask)
        mesh = surface.build_mesh()

        self.assertTrue(mesh.is_watertight)
        np.testing.assert_allclose(mesh.bounds[:, 1], [0, 30], atol=1e-5)
        x, y, _ = mesh.vertices.T
        cap = x[y > 25]
        spout = x[(y > 20) & (y < 23)]
        self.assertAlmostEqual(cap.min() - spout.min(), 8.1, delta=.25)
        self.assertAlmostEqual(cap.max(), spout.max(), delta=.05)
        textured = surface.texture(mesh)
        np.testing.assert_allclose(textured.vertices[:len(mesh.vertices)], mesh.vertices)
        np.testing.assert_allclose(textured.visual.uv[:, 1], textured.vertices[:, 1] / 30, atol=1e-6)
        flank = np.abs(textured.face_normals[:, 1]) < .7
        self.assertLess(np.ptp(textured.visual.uv[textured.faces[flank], 0], axis=1).max(), .5)
        vertices = textured.vertices
        protrusion = (vertices[:, 0] < cap.min() - 4) & (vertices[:, 1] > 19) & (vertices[:, 1] < 24)
        colors = trimesh.visual.color.uv_to_color(textured.visual.uv[protrusion], textured.visual.material.baseColorTexture)
        self.assertGreater(np.mean(colors[:, 2] > colors[:, 1]), .8)

    def test_quick_mesh_photo_alignment_keeps_original_depth_and_topology(self):
        mask = np.zeros((96, 104), dtype=bool)
        mask[8:90, 28:88] = True
        mask[24:38, 10:28] = True
        image = Image.new("RGB", (104, 96), "#716142")
        surface = FrontSurface(image, mask)
        mesh = profile_mesh([[9, y] for y in np.linspace(0, 30, 61)])
        aligned = surface.align_mesh(mesh)

        np.testing.assert_array_equal(aligned.faces, mesh.faces)
        np.testing.assert_array_equal(aligned.vertices[:, 1:], mesh.vertices[:, 1:])
        x, y, _ = aligned.vertices.T
        cap = x[(y > 25) & (y < 27)]
        spout = x[(y > 20) & (y < 22)]
        self.assertGreater(cap.min() - spout.min(), 5)
        self.assertAlmostEqual(cap.max(), spout.max(), delta=.5)

if __name__=='__main__':unittest.main()
