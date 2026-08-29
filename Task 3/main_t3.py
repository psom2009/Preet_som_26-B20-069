import cv2
import numpy as np
import os


# ============================================================
# TASK 3 - OBSTACLE & POTHOLE DETECTION
# ============================================================

# Folder names
INPUT_FOLDER = "input_t3"
OUTPUT_FOLDER = "output_t3"


# ============================================================
# CREATE OUTPUT FOLDER
# ============================================================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ============================================================
# DETECTION FUNCTION
# ============================================================

def detect_obstacles_and_potholes(image):

    # Make a copy so the original image is not changed
    result = image.copy()

    height, width = image.shape[:2]

    # --------------------------------------------------------
    # Convert image to HSV
    # --------------------------------------------------------

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # --------------------------------------------------------
    # Detect WHITE regions
    #
    # According to the task, potholes are represented by
    # white circular blobs.
    # --------------------------------------------------------

    lower_white = np.array([0, 0, 160])
    upper_white = np.array([180, 100, 255])

    white_mask = cv2.inRange(
        hsv,
        lower_white,
        upper_white
    )

    # --------------------------------------------------------
    # Remove small noise
    # --------------------------------------------------------

    kernel = np.ones((5, 5), np.uint8)

    white_mask = cv2.morphologyEx(
        white_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    white_mask = cv2.morphologyEx(
        white_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # --------------------------------------------------------
    # Find white-object contours
    # --------------------------------------------------------

    contours, _ = cv2.findContours(
        white_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    potholes = []

    # ========================================================
    # POTHOLE DETECTION
    # ========================================================

    for contour in contours:

        area = cv2.contourArea(contour)

        # Ignore very small regions
        if area < 80:
            continue

        perimeter = cv2.arcLength(
            contour,
            True
        )

        if perimeter <= 0:
            continue

        # Circularity:
        #
        # 1.0 = perfect circle
        # lower values = less circular
        #
        circularity = (
            4 * np.pi * area
        ) / (
            perimeter * perimeter
        )

        x, y, w, h = cv2.boundingRect(contour)

        if h == 0:
            continue

        aspect_ratio = w / float(h)

        # Pothole conditions
        if (
            circularity >= 0.50
            and 0.40 <= aspect_ratio <= 2.50
            and w >= 8
            and h >= 8
        ):

            potholes.append({
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "area": area
            })

    # ========================================================
    # OBSTACLE DETECTION
    # ========================================================

    # Convert to grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Smooth image
    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    # --------------------------------------------------------
    # Adaptive threshold helps when lighting changes
    # --------------------------------------------------------

    obstacle_mask = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        5
    )

    # Remove noise
    obstacle_mask = cv2.morphologyEx(
        obstacle_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    obstacle_mask = cv2.morphologyEx(
        obstacle_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    obstacle_contours, _ = cv2.findContours(
        obstacle_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    obstacles = []

    for contour in obstacle_contours:

        area = cv2.contourArea(contour)

        # Ignore tiny objects
        if area < 500:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        # Ignore extremely small bounding boxes
        if w < 15 or h < 15:
            continue

        # Ignore objects touching image boundaries
        if (
            x <= 1
            or y <= 1
            or x + w >= width - 1
            or y + h >= height - 1
        ):
            continue

        # ----------------------------------------------------
        # Check whether the object is already a pothole
        # ----------------------------------------------------

        center_x = x + w // 2
        center_y = y + h // 2

        already_pothole = False

        for pothole in potholes:

            px = pothole["x"]
            py = pothole["y"]
            pw = pothole["w"]
            ph = pothole["h"]

            if (
                px <= center_x <= px + pw
                and
                py <= center_y <= py + ph
            ):
                already_pothole = True
                break

        if already_pothole:
            continue

        # ----------------------------------------------------
        # Store obstacle
        # ----------------------------------------------------

        obstacles.append({
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "area": area
        })

    # ========================================================
    # DRAW POTHOLES
    # ========================================================

    for i, pothole in enumerate(
        potholes,
        start=1
    ):

        x = pothole["x"]
        y = pothole["y"]
        w = pothole["w"]
        h = pothole["h"]

        # Blue rectangle for pothole
        cv2.rectangle(
            result,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )

        # Label
        label = (
            f"Pothole {i}: "
            f"({x}, {y})"
        )

        cv2.putText(
            result,
            label,
            (x, max(y - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2,
            cv2.LINE_AA
        )

    # ========================================================
    # DRAW OBSTACLES
    # ========================================================

    for i, obstacle in enumerate(
        obstacles,
        start=1
    ):

        x = obstacle["x"]
        y = obstacle["y"]
        w = obstacle["w"]
        h = obstacle["h"]

        # Red rectangle for obstacle
        cv2.rectangle(
            result,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            2
        )

        # Label
        label = (
            f"Obstacle {i}: "
            f"({x}, {y})"
        )

        cv2.putText(
            result,
            label,
            (x, max(y - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            2,
            cv2.LINE_AA
        )

    # ========================================================
    # DISPLAY TOTAL COUNTS
    # ========================================================

    # Background rectangle for better readability
    cv2.rectangle(
        result,
        (10, 10),
        (270, 85),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        result,
        f"Potholes: {len(potholes)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        result,
        f"Obstacles: {len(obstacles)}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
        cv2.LINE_AA
    )

    return result, potholes, obstacles


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    # Check input folder
    if not os.path.exists(INPUT_FOLDER):

        print()
        print("ERROR: Input folder not found!")
        print()
        print(f"Please create this folder:")
        print(f"    {INPUT_FOLDER}")
        print()

        return

    # Supported image formats
    supported_formats = (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".tif",
        ".tiff"
    )

    # Get image files
    image_files = [
        file
        for file in os.listdir(INPUT_FOLDER)
        if file.lower().endswith(supported_formats)
    ]

    # Check if input folder contains images
    if len(image_files) == 0:

        print()
        print("ERROR: No images found in input_t3!")
        print()
        print(
            "Put your Task 3 images inside "
            "'input_t3' and run the program again."
        )
        print()

        return

    print()
    print("=" * 60)
    print("TASK 3 - OBSTACLE & POTHOLE DETECTION")
    print("=" * 60)
    print()

    print(
        f"Images found: {len(image_files)}"
    )

    print()

    total_potholes = 0
    total_obstacles = 0

    # ========================================================
    # PROCESS EACH IMAGE
    # ========================================================

    for image_number, filename in enumerate(
        image_files,
        start=1
    ):

        print("-" * 60)
        print(
            f"Processing {image_number}/"
            f"{len(image_files)}: {filename}"
        )

        input_path = os.path.join(
            INPUT_FOLDER,
            filename
        )

        # Read image
        image = cv2.imread(input_path)

        # Check if image was successfully loaded
        if image is None:

            print(
                f"WARNING: Could not read {filename}"
            )

            continue

        # Detect objects
        result, potholes, obstacles = (
            detect_obstacles_and_potholes(image)
        )

        # ----------------------------------------------------
        # Print pothole information
        # ----------------------------------------------------

        print(
            f"Potholes detected: "
            f"{len(potholes)}"
        )

        for i, pothole in enumerate(
            potholes,
            start=1
        ):

            print(
                f"  Pothole {i}: "
                f"x={pothole['x']}, "
                f"y={pothole['y']}, "
                f"width={pothole['w']}, "
                f"height={pothole['h']}"
            )

        # ----------------------------------------------------
        # Print obstacle information
        # ----------------------------------------------------

        print(
            f"Obstacles detected: "
            f"{len(obstacles)}"
        )

        for i, obstacle in enumerate(
            obstacles,
            start=1
        ):

            print(
                f"  Obstacle {i}: "
                f"x={obstacle['x']}, "
                f"y={obstacle['y']}, "
                f"width={obstacle['w']}, "
                f"height={obstacle['h']}"
            )

        # ----------------------------------------------------
        # Save result
        # ----------------------------------------------------

        name, extension = os.path.splitext(
            filename
        )

        output_filename = (
            f"{name}_detected{extension}"
        )

        output_path = os.path.join(
            OUTPUT_FOLDER,
            output_filename
        )

        success = cv2.imwrite(
            output_path,
            result
        )

        if success:

            print(
                f"Saved output: "
                f"{output_filename}"
            )

        else:

            print(
                f"ERROR: Could not save "
                f"{output_filename}"
            )

        total_potholes += len(potholes)
        total_obstacles += len(obstacles)

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()
    print("=" * 60)
    print("TASK 3 COMPLETED")
    print("=" * 60)

    print(
        f"Total potholes detected: "
        f"{total_potholes}"
    )

    print(
        f"Total obstacles detected: "
        f"{total_obstacles}"
    )

    print(
        f"Output folder: {OUTPUT_FOLDER}"
    )

    print("=" * 60)
    print()


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":
    main()