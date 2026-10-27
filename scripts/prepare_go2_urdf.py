"""Generate a mesh-free visual variant of the retained official Go2 URDF."""

import copy
import xml.etree.ElementTree as ET

from go2_gym import RESOURCES_DIR


def main() -> None:
    directory = RESOURCES_DIR / "robots/go2/urdf"
    source = directory / "go2_source.urdf"
    tree = ET.parse(source)
    root = tree.getroot()
    if root.findall(".//collision/geometry/mesh"):
        raise ValueError("Expected primitive collision shapes in the official URDF")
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
    # Only visual elements change. Joint/link frames, inertials, collision
    # geometry, limits, and fixed-joint metadata remain from the official file.
    output = directory / "go2_primitives.urdf"
    if hasattr(ET, "indent"):
        ET.indent(tree, space="  ")
    tree.write(output, encoding="utf-8", xml_declaration=True)
    print(f"Generated {output}")


if __name__ == "__main__":
    main()
