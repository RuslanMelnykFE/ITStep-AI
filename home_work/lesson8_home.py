# Відкрийте відео data/lesson_pose/squat.mp4
# Ваша задача рахувати кількість присідань.
# Отримайте перший кадр та виділіть основні точки.
# Отримайте координати 3-ох точок ноги
# Визначте кут між цими трьома точками. Скористайтесь
# функцією utils.get_angle(x1, y1, x2, y2, x3, y3) де x2, y2 –
# координати коліна(центральна точка)
# Запустіть відео та добавте на сам кадр кут згинання ніг.
# Визначіть нижню межу кута(якщо людина опустилась
# нижче вважаємо що вона достатньо опустилась) та верхню
# межу кута(якщо людина піднялась вище вважаємо що вона
# достатньо піднялась)
# Добавте кількість присідань та кут на кожен кадр.


import cv2
import ultralytics
from utils import get_angle


model = ultralytics.YOLO('yolo11s-pose.pt')


def get_frame(cap):
    success, frame = cap.read()
    frame = cv2.resize(frame, None, fx=0.75, fy=0.75)

    return success, frame


def get_xy(img):
    result = model.predict(
        img,
        device='mps',
    )[0]

    keypoints = result.keypoints
    xy = keypoints.xy.cpu().numpy()

    return xy


def get_coords_keypoint(xy, keypoint_num):
    x, y = xy[0, keypoint_num]
    x = int(x)
    y = int(y)

    return [x, y]


def get_control_keypoints(xy):
    x1, y1 = get_coords_keypoint(xy, 12)
    x2, y2 = get_coords_keypoint(xy, 14)
    x3, y3 = get_coords_keypoint(xy, 16)

    return [[x1, y1], [x2, y2], [x3, y3]]


def show_keypoint(img, xy_keypoint, color):
    x, y = xy_keypoint

    cv2.circle(
        img,
        (x, y),
        15,
        color,
        thickness = -1
    )

def show_ellipse(img, coords_keypoints, angle):
    x, y = coords_keypoints[1]
    show_text(img, f'{angle}', x - 130, y + 15)
    cv2.ellipse(
        img,
        (x - 15, y),
        (40, 40),
        0,
        95,
       int(angle) + 90,
        (0, 255, 255),
        -1
    )


def show_lines(img, coords_keypoints):
    cv2.line(img, coords_keypoints[0], coords_keypoints[1], (255, 255, 0), 3)
    cv2.line(img, coords_keypoints[1], coords_keypoints[2], (255, 255, 0), 3)


def show_keypoints(img, coords_keypoints):
    colors = [(255, 0, 0), (0, 0, 255), (0, 255, 0)]

    for idx, xy in enumerate(coords_keypoints):
        show_keypoint(img, xy, colors[idx])


def show_text(img, text, x, y):
    cv2.putText(
        img,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 0)
    )


def show_info_angle(img, coords_keypoints, angle):
    show_keypoints(img, coords_keypoints)
    show_ellipse(img, coords_keypoints, angle)
    show_lines(img, coords_keypoints)


def get_total_squats(angle, total_squats, is_squatting):
    upper_limit = 170
    bottom_limit = 60

    if angle < bottom_limit and not is_squatting:
        is_squatting = True

    if angle > upper_limit and is_squatting:
        total_squats += 1
        is_squatting = False

    return total_squats , is_squatting


def start_video(path):
    cap = cv2.VideoCapture(path)
    total_squats = 0
    is_squatting = False

    while True:
        success, frame = get_frame(cap)

        if not success:
            break

        xy = get_xy(frame)
        control_keypoints = get_control_keypoints(xy)
        angle = int(get_angle(control_keypoints))
        total_squats, is_squatting = get_total_squats(angle, total_squats, is_squatting)

        show_info_angle(frame, control_keypoints, angle)
        show_text(frame, f'Number of squats: {total_squats}', 10,60)

        cv2.imshow('result', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.waitKey(0)
    cv2.destroyAllWindows()

start_video('../data/lesson_pose/squat.mp4')