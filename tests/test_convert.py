import json
import os
import tempfile
import unittest

from PIL import Image

import convert as via2coco


VIA_V1_ANNOTATIONS = {
    "img1.jpg12345": {
        "filename": "img1.jpg",
        "regions": {
            "0": {
                "shape_attributes": {
                    "name": "polygon",
                    "all_points_x": [1, 5, 5, 1],
                    "all_points_y": [1, 1, 5, 5],
                },
                "region_attributes": {"label": "balloon"},
            },
            "1": {
                "shape_attributes": {
                    "name": "polygon",
                    "all_points_x": [10, 12, 12, 10],
                    "all_points_y": [10, 10, 12, 12],
                },
                "region_attributes": {},
            },
            "2": {
                "shape_attributes": {
                    "name": "polygon",
                    "all_points_x": [0, 1, 1],
                    "all_points_y": [0, 0, 1],
                },
                "region_attributes": {"label": "unknown"},
            },
        },
    }
}

VIA_V2_ANNOTATIONS = {
    "_via_settings": {},
    "_via_img_metadata": {
        "img1.jpg12345": {
            "filename": "img1.jpg",
            "regions": [
                {
                    "shape_attributes": {
                        "name": "rect",
                        "x": 2,
                        "y": 3,
                        "width": 4,
                        "height": 5,
                    },
                    "region_attributes": {"label": "balloon"},
                },
                {
                    "shape_attributes": {"name": "circle", "cx": 0, "cy": 0, "r": 1},
                    "region_attributes": {"label": "balloon"},
                },
            ],
        }
    },
    "_via_attributes": {},
}


class ConvertTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.imgdir = self.tmpdir.name
        Image.new("RGB", (20, 20)).save(os.path.join(self.imgdir, "img1.jpg"))

    def tearDown(self):
        self.tmpdir.cleanup()

    def _write_annotations(self, annotations):
        annpath = os.path.join(self.imgdir, "via_region_data.json")
        with open(annpath, "w") as f:
            json.dump(annotations, f)
        return annpath

    def test_via_v1_polygon(self):
        annpath = self._write_annotations(VIA_V1_ANNOTATIONS)

        coco = via2coco.convert(
            imgdir=self.imgdir, annpath=annpath, categories=["balloon"]
        )

        self.assertEqual(len(coco["images"]), 1)
        self.assertEqual(coco["images"][0]["width"], 20)
        self.assertEqual(coco["images"][0]["height"], 20)
        self.assertEqual(coco["categories"][0]["id"], 1)

        self.assertEqual(len(coco["annotations"]), 2)

        first, second = coco["annotations"]
        self.assertEqual(first["bbox"], [1, 1, 4, 4])
        self.assertAlmostEqual(first["area"], 16)
        self.assertEqual(first["segmentation"], [[1, 1, 5, 1, 5, 5, 1, 5]])
        self.assertEqual(first["category_id"], 1)

        self.assertEqual(second["category_id"], 1)
        self.assertEqual(second["bbox"], [10, 10, 2, 2])

    def test_via_v2_rect_and_unsupported_shape(self):
        annpath = self._write_annotations(VIA_V2_ANNOTATIONS)

        coco = via2coco.convert(
            imgdir=self.imgdir, annpath=annpath, categories=["balloon"]
        )

        self.assertEqual(len(coco["images"]), 1)
        self.assertEqual(len(coco["annotations"]), 1)

        annotation = coco["annotations"][0]
        self.assertEqual(annotation["bbox"], [2, 3, 4, 5])
        self.assertEqual(annotation["area"], 20)
        self.assertEqual(annotation["segmentation"], [[2, 3, 6, 3, 6, 8, 2, 8]])

    def test_imgdir_without_trailing_separator(self):
        annpath = self._write_annotations(VIA_V1_ANNOTATIONS)

        coco = via2coco.convert(
            imgdir=self.imgdir, annpath=annpath, categories=["balloon"]
        )

        self.assertEqual(coco["images"][0]["file_name"], "img1.jpg")

    def test_mismatched_super_categories_raise(self):
        annpath = self._write_annotations(VIA_V1_ANNOTATIONS)

        with self.assertRaises(ValueError):
            via2coco.convert(
                imgdir=self.imgdir,
                annpath=annpath,
                categories=["balloon", "rib"],
                super_categories=["N/A"],
            )

    def test_first_class_index(self):
        annpath = self._write_annotations(VIA_V1_ANNOTATIONS)

        coco = via2coco.convert(
            imgdir=self.imgdir,
            annpath=annpath,
            categories=["balloon"],
            first_class_index=0,
        )

        self.assertEqual(coco["categories"][0]["id"], 0)
        self.assertEqual(coco["annotations"][0]["category_id"], 0)

    def test_output_file(self):
        annpath = self._write_annotations(VIA_V1_ANNOTATIONS)
        output_path = os.path.join(self.imgdir, "coco.json")

        via2coco.convert(
            imgdir=self.imgdir,
            annpath=annpath,
            categories=["balloon"],
            output_file_name=output_path,
        )

        with open(output_path) as f:
            saved = json.load(f)
        self.assertEqual(len(saved["annotations"]), 2)

    def test_get_segmenation_alias(self):
        self.assertIs(via2coco.get_segmenation, via2coco.get_segmentation)


if __name__ == "__main__":
    unittest.main()
