"""Generate Go2 URDF variants with the WTW-Go2 physical model."""

import copy
import xml.etree.ElementTree as ET

from go2_gym import RESOURCES_DIR


def _required(parent: ET.Element, path: str) -> ET.Element:
    element = parent.find(path)
    if element is None:
        raise ValueError(f"Missing URDF element {path}: {parent.get('name')}")
    return element


def main() -> None:
    directory = RESOURCES_DIR / "robots/go2/urdf"
    source = directory / "go2_source.urdf"
    tree = ET.parse(source)
    root = tree.getroot()
    # Match WTW-Go2 while retaining the official source for provenance.
    removed_links = {
        link.get("name") for link in root.findall("link")
        if link.get("name", "").endswith("_rotor")
        or link.get("name") == "front_camera"
    }
    for node in list(root):
        if (
            node.tag == "link" and node.get("name") in removed_links
        ) or (
            node.tag == "joint" and _required(node, "child").get("link") in removed_links
        ):
            root.remove(node)
    for joint in root.findall("joint"):
        if joint.get("name", "").endswith("_calf_joint"):
            limit = _required(joint, "limit")
            limit.set("effort", "35.55")
            limit.set("velocity", "20.07")
    for link in root.findall("link"):
        if link.get("name", "").endswith("_thigh"):
            _required(link, "collision/geometry/box").set("size", "0.11 0.0245 0.034")
    if root.findall(".//collision/geometry/mesh"):
        raise ValueError("Expected primitive collision shapes in the official URDF")

    visual_root = copy.deepcopy(root)
    for mesh in visual_root.findall(".//visual/geometry/mesh"):
        filename = mesh.get("filename")
        if filename is None:
            raise ValueError("Visual mesh has no filename")
        mesh.set("filename", filename.replace(
            "package://go2_description/dae/", "../dae/"
        ))

    for link in root.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
        for collision in link.findall("collision"):
            visual = ET.SubElement(link, "visual")
            for name in ("origin", "geometry"):
                node = collision.find(name)
                if node is not None:
                    visual.append(copy.deepcopy(node))
            material = ET.SubElement(visual, "material", name="primitive_gray")
            ET.SubElement(material, "color", rgba="0.35 0.4 0.45 1")
    for name, variant in (
        ("go2_visual.urdf", visual_root),
        ("go2_primitives.urdf", root),
    ):
        tree = ET.ElementTree(variant)
        if hasattr(ET, "indent"):
            ET.indent(tree, space="  ")
        output = directory / name
        tree.write(output, encoding="utf-8", xml_declaration=True)
        print(f"Generated {output}")


if __name__ == "__main__":
    main()
