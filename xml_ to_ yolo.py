import os
import xml.etree.ElementTree as ET

# -----------------------------
# PATHS
# -----------------------------
XML_DIR = "data/annotations_xml"
IMG_DIR = "data/images"
YOLO_DIR = "data/labels_yolo"

# -----------------------------
# CLASSES
# -----------------------------
CLASSES = ["banana", "orange", "apple"]

os.makedirs(YOLO_DIR, exist_ok=True)

skipped_files = 0

for xml_file in os.listdir(XML_DIR):

    if not xml_file.endswith(".xml"):
        continue

    xml_path = os.path.join(XML_DIR, xml_file)

    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        size = root.find("size")
        img_width = int(size.find("width").text)
        img_height = int(size.find("height").text)

        # 🔴 Skip invalid image sizes
        if img_width == 0 or img_height == 0:
            skipped_files += 1
            print(f"⚠️ Skipping {xml_file} (invalid image size)")
            continue

        txt_file = xml_file.replace(".xml", ".txt")
        txt_path = os.path.join(YOLO_DIR, txt_file)

        with open(txt_path, "w") as f:
            for obj in root.findall("object"):
                class_name = obj.find("name").text

                if class_name not in CLASSES:
                    continue

                class_id = CLASSES.index(class_name)

                bndbox = obj.find("bndbox")
                xmin = float(bndbox.find("xmin").text)
                ymin = float(bndbox.find("ymin").text)
                xmax = float(bndbox.find("xmax").text)
                ymax = float(bndbox.find("ymax").text)

                # 🔴 Skip invalid boxes
                if xmax <= xmin or ymax <= ymin:
                    continue

                x_center = ((xmin + xmax) / 2) / img_width
                y_center = ((ymin + ymax) / 2) / img_height
                width = (xmax - xmin) / img_width
                height = (ymax - ymin) / img_height

                f.write(f"{class_id} {x_center} {y_center} {width} {height}\n")

    except Exception as e:
        skipped_files += 1
        print(f"❌ Error in {xml_file}: {e}")

print("✅ XML to YOLO conversion completed")
print(f"⚠️ Skipped files: {skipped_files}")