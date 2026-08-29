import cv2
import numpy as np
import os


def detect_lanes(image):

    original = image.copy()

    height, width = image.shape[:2]

    # Convert image to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Reduce noise
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Detect edges
    edges = cv2.Canny(blur, 50, 150)

    # Create region of interest
    mask = np.zeros_like(edges)

    roi = np.array([[
        (0, height),
        (width, height),
        (int(width * 0.65), int(height * 0.55)),
        (int(width * 0.35), int(height * 0.55))
    ]], dtype=np.int32)

    cv2.fillPoly(mask, roi, 255)

    # Keep only road region
    road_edges = cv2.bitwise_and(edges, mask)

    # Detect lane lines
    lines = cv2.HoughLinesP(
        road_edges,
        1,
        np.pi / 180,
        threshold=50,
        minLineLength=50,
        maxLineGap=100
    )

    left_lines = []
    right_lines = []

    if lines is not None:

        for line in lines:

            x1, y1, x2, y2 = line.ravel()

            if x2 == x1:
                continue

            slope = (y2 - y1) / (x2 - x1)

            # Left lane
            if slope < -0.5:
                left_lines.append((x1, y1, x2, y2))

            # Right lane
            elif slope > 0.5:
                right_lines.append((x1, y1, x2, y2))

    # Find average lane
    def get_average_line(lines):

        if len(lines) == 0:
            return None

        x_points = []
        y_points = []

        for x1, y1, x2, y2 in lines:

            x_points.extend([x1, x2])
            y_points.extend([y1, y2])

        slope, intercept = np.polyfit(x_points, y_points, 1)

        return slope, intercept

    left_lane = get_average_line(left_lines)
    right_lane = get_average_line(right_lines)

    result = original.copy()

    y_bottom = height
    y_top = int(height * 0.55)

    left_points = None
    right_points = None

    # -------------------------
    # Draw left lane
    # -------------------------

    if left_lane is not None:

        slope, intercept = left_lane

        x_bottom = int((y_bottom - intercept) / slope)
        x_top = int((y_top - intercept) / slope)

        left_points = [
            (x_bottom, y_bottom),
            (x_top, y_top)
        ]

    # -------------------------
    # Draw right lane
    # -------------------------

    if right_lane is not None:

        slope, intercept = right_lane

        x_bottom = int((y_bottom - intercept) / slope)
        x_top = int((y_top - intercept) / slope)

        right_points = [
            (x_bottom, y_bottom),
            (x_top, y_top)
        ]

    # -------------------------
    # Highlight drivable area
    # -------------------------

    if left_points is not None and right_points is not None:

        polygon = np.array([
            left_points[0],
            left_points[1],
            right_points[1],
            right_points[0]
        ], dtype=np.int32)

        overlay = result.copy()

        cv2.fillPoly(
            overlay,
            [polygon],
            (0, 255, 0)
        )

        result = cv2.addWeighted(
            overlay,
            0.35,
            result,
            0.65,
            0
        )

        # Draw lane boundaries
        cv2.line(
            result,
            left_points[0],
            left_points[1],
            (0, 255, 0),
            6
        )

        cv2.line(
            result,
            right_points[0],
            right_points[1],
            (0, 255, 0),
            6
        )

    # If only one lane is detected
    else:

        if left_points is not None:

            cv2.line(
                result,
                left_points[0],
                left_points[1],
                (0, 255, 0),
                6
            )

        if right_points is not None:

            cv2.line(
                result,
                right_points[0],
                right_points[1],
                (0, 255, 0),
                6
            )

    return result


# ======================================
# INPUT AND OUTPUT FOLDERS
# ======================================

input_folder = "input"
output_folder = "output"

os.makedirs(output_folder, exist_ok=True)


# ======================================
# YOUR TASK 2 IMAGE NAMES
# ======================================

image_names = [
    "1.png",
    "2.png",
    "3.png",
    "4.jpeg",
    "5.jpeg",
    "6.jpeg",
    "7.jpeg",
    "8.jpeg",
    "9.jpeg",
    "10.jpeg"
]


# ======================================
# PROCESS ALL IMAGES
# ======================================

for filename in image_names:

    input_path = os.path.join(input_folder, filename)

    print("Processing:", filename)

    image = cv2.imread(input_path)

    if image is None:

        print("ERROR: Could not read", filename)
        continue

    result = detect_lanes(image)

    # Create output name
    name, extension = os.path.splitext(filename)

    output_filename = name + "_output" + extension

    output_path = os.path.join(
        output_folder,
        output_filename
    )

    # Save result
    cv2.imwrite(output_path, result)

    print("Saved:", output_path)


print("\n================================")
print("Task 2 completed successfully!")
print("================================")