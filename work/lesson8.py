import cv2
import ultralytics

model = ultralytics.YOLO('yolo11s-pose.pt')

def get_coords_keypoint(xy, keypoint):
    x, y = xy[0, keypoint]
    x = int(x)
    y = int(y)

    return [x, y]


# ========================================================================================== #
# Завдання 1
# Відкрийте відео data/lesson_pose/sitting.mp4
# Отримайте перший кадр
# Покажіть його, за потреби змініть розмір
cap = cv2.VideoCapture('../data/lesson_pose/sitting.mp4')

success, frame = cap.read()
frame = cv2.resize(frame, None, fx=1.5, fy=1.5)

cv2.imshow('frame', frame)

# ========================================================================================== #
# Завдання 2
# Застосуйте модель YOLO Pose
# Отримайте результати (result) та виведіть їх на екран
# Використайте параметри device

result = model.predict(
    frame,
    device='mps',
    conf=0.6
)[0]

print('========================================================================================== \n'
      'RESULT:')
print(result)

# ========================================================================================== #
# Завдання 3
# Користуючись методом plot() отримайте зображення з
# рамками та підписами і покажіть його.

res_frame = result.plot()
cv2.imshow('result', res_frame)

# ========================================================================================== #
# Завдання 4
# ● Отримайте інформацію про ключові точки(keypoints)
# ● Виведіть її на екран
# ● Отримайте координати точок(xy)
# ● Виведіть координати на екран разом з типом даних та
# розміром(позбудьтесь тензорів за допомогою cpu() та numpy())
keypoints = result.keypoints

print('========================================================================================== \n'
      'KEYPOINTS:')
print(keypoints)

xy = keypoints.xy.cpu().numpy()
print('========================================================================================== \n'
      'COORDS:')
print(xy)

# ========================================================================================== #
# Завдання 5
# ● Отримайте координати для лівого коліна, лівої руки,
# правої руки для першого об’єкта
# ● Намалюйте ці точки на зображенні:
# ○ ліве коліно – зелений
# ○ ліва рука – червоний
# ○ права рука – білий
left_knee_x, left_knee_y = get_coords_keypoint(xy, 13)
left_wrist_x , left_wrist_y = get_coords_keypoint(xy, 9)
right_wrist_x , right_wrist_y = get_coords_keypoint(xy, 10)

cv2.circle(
    frame,
    (left_knee_x, left_knee_y),
    15,
    (0, 255, 0),
    thickness = 2
)

cv2.circle(
    frame,
    (left_wrist_x, left_wrist_y),
    15,
    (0, 0, 255),
    thickness = 2
)

cv2.circle(
    frame,
    (right_wrist_x, right_wrist_y),
    15,
    (255, 255, 255),
    thickness = 2
)

# cv2.imshow('result circle', frame)

# ========================================================================================== #
# Завдання 6
# Для кожного кадру на відео намалюйте координати для
# лівого коліна, лівої руки, правої руки
# Беріть координати для першого об’єкта

def show_coords(img, x, y, color):
    coords = {
        'x': x,
        'y': y,
    }

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2

    (_, text_height), baseline = cv2.getTextSize(
        "Ag", font, font_scale, thickness
    )

    line_height = text_height + baseline + 10
    line_y = y - len(coords) * line_height - 10

    for idx, (key, value) in enumerate(coords.items()):
        cv2.putText(
            img,
            f'{key}: {value}',
            (x, line_y + idx * line_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            thickness,
        )

# ========================================================================================== #
# Завдання 7
# Під час відео обраховуйте кількість присідань.
# Вважайте що людина присіла якщо рука опустилась нижче коліна.
# Кількість присідань відображайте на кадрі(cv2.putText)

# Завдання 8
# Модифікуйте код щоб кількість присідань виводилась правильно. Для цього вам потрібно визначати чи людина
# зараз присідає чи піднімається за правилом:
# ● якщо рука нижче коліна то людина встає
# ● якщо рука вище коліна – присідає
# Рахуйте лише ті присідання які відбулись коли людина присідає та рука опинилась нижче коліна.
# Разом з кількістю присідань відображайте чи людина присідає чи встає

def show_is_squatting(img, is_squatting):
    if is_squatting:
        text = 'a person squats'
    else:
        text = 'a person stands up'

    cv2.putText(
        img,
        text,
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        thickness = 2
    )

def counter_squats(img, right_y, control_y, counter_values):
    total_squats, is_squatting = counter_values.values()

    if right_y < control_y and is_squatting:
        total_squats += 1

    is_squatting = right_y > control_y

    cv2.putText(
        img,
        f'Number of squats: {total_squats}',
        (30, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        thickness = 2
    )

    show_is_squatting(img, is_squatting)

    return {
        'total_squats': total_squats,
        'is_squatting': is_squatting,
    }

# ========================================================================================== #
# Завдання 9
# ● Отримайте 258 кадр з відео
# ● Застосуйте модель
# ● Отримайте результати(result)
# ● Отримайте дані про рамки(boxes)
# ● Отримайте дані про рамку для першого об’єкта та виведіть їх
# ● Відобразіть результати(метод plot())
# ● Зробіть висновки

def get_info_box(boxes):
    box = boxes[0]
    print('========================================================================================== \n'
          'BOX:')
    print(box)


# ========================================================================================== #
# Завдання 10
# Створіть функцію get_box_area(box)
# Параметри:
# ● box – інформація про рамку об’єкта
# Функція повинна
# ● отримати дані про рамки у форматі xywh
# ● позбудьтесь тензорів
# ● отримайте ширину(w) та висоту(h) рамки
# ● поверніть площу рамки
# За допомогою функцій get_box_area покажіть площі
# рамок для кожного об’єкта на 200 кадрі

def get_box_area(box):
    x, y, w, h = box.xywh.cpu().numpy()[0]
    return int(w * h)

# ========================================================================================== #
# Завдання 11
# Створіть функцію get_largets_box_id(boxes)
# Параметри:
# ● boxes – інформація про рамки всіх об’єктів
# Функція повинна індекс рамки з найбільшою площею.
# Скористайтесь функцією get_box_area


def show_frame(result_img, num_frame):
    result_plot = result_img.plot()

    cv2.putText(
        frame,
        f'Frame #{num_frame}',
        (30, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        thickness=2
    )

    cv2.imshow(f'Frame {num_frame}', result_plot)

def show_frames(result_img, num_frame):
    boxes = result_img.boxes

    if num_frame == 200:
        for idx, box in enumerate(boxes):
            box_area = get_box_area(box)

            print('========================================================================================== \n'
                  f'BOX {idx} area: {box_area} px')

        show_frame(result_img, num_frame)

    if num_frame == 258:
        get_info_box(boxes)
        show_frame(result_img, num_frame)


def squats(img, coords, counter_values):
    left_knee_x, left_knee_y = get_coords_keypoint(coords, 13)
    left_wrist_x, left_wrist_y = get_coords_keypoint(coords, 9)
    right_wrist_x, right_wrist_y = get_coords_keypoint(coords, 10)

    # Завдання 6
    show_coords(img, left_knee_x, left_knee_y, (0, 255, 0))
    show_coords(img, right_wrist_x, right_wrist_y, (0, 0, 255))
    show_coords(img, left_wrist_x, left_wrist_y, (255, 255, 255))

    # Завдання 7, 8
    return counter_squats(
        img,
        right_wrist_y,
        left_knee_y,
        counter_values
    )

total_counter = {
    'total_squats': 0,
    'is_squatting': False,
}

total_frames = 0

while True:
    success, frame = cap.read()
    total_frames += 1

    if not success:
        break

    frame = cv2.resize(frame, None, fx=1.5, fy=1.5)

    result = model.predict(
        frame,
        device='mps',
        conf=0.6
    )[0]

    keypoints = result.keypoints
    xy = keypoints.xy.cpu().numpy()

    total_counter = squats(frame, xy, total_counter)


    cv2.imshow('result coords', frame)
    show_frames(result, total_frames)

    if total_frames == 258:
        break

    if total_frames == 258 & cv2.waitKey(30) & 0xFF == ord('q'):
        break

# ========================================================================================== #
#


# img = cv2.imread('../data/lesson_pose/human.jpg')
#
# results = model.predict(img)
# result = results[0]
#
# res_img = result.plot()
#
# # ключові точки
# keypoints = result.keypoints
#
# # ймовірності для кожної точки
# conf = keypoints.conf
#
# # print(conf)
# # print(conf.shape)  # (кількість людей, кількість точок(17))
#
# # координати xy
# xy = keypoints.xy
#
# # print(xy)
# # print(xy.shape) # (кількість людей, кількість точок(17), координати)
#
# # координати правої долоні
# xy_right_hand = xy[0, 10]  # людина 0, точка 10
# xy_right_hand = xy_right_hand.cpu()  # відключити від графічного процесора
# xy_right_hand = xy_right_hand.numpy()  # перевести у звичайний масив
#
# x, y = xy_right_hand
#
# # треба перевести в int
# x = int(x)
# y = int(y)
#
# # print(x)
# # print(y)
#
# # намалювати коло на зображення
# cv2.circle(
#     img,   # зображення де малювати коло
#     (x, y),     # координати центру
#     20,         # радіус кола
#     (255, 0, 0),  # колір у bgr(тут синій)
#     -1                 # товщина лінії(-1 означає повністю заповнене коло)
# )
#
# # накласти текст на зображення
# cv2.putText(
#     img,                  # зображення
#     'Right hand',    # текст
#     (x+30, y-30),     # нижня ліва точка початку тексту
#     cv2.FONT_HERSHEY_SIMPLEX,    # шрифт
#     0.8,          # розмір шрифту(відсоток до стандарту)
#     (0, 0, 0),      # колір у bgr(тут чорний)
#     2           # товщина ліній
#
# )
#
# xy = xy.cpu().numpy()
# # ліва стопа
# x_left_foot, y_left_foot = xy[0, 15]
#
# # праве плече
# x_right_shoulder, y_right_shoulder = xy[0, 6]
#
# # чи справді праве плече знаходиться правіше за ліву стопу
# if x_right_shoulder > x_left_foot:
#     print("праве плече знаходиться правіше за ліву стопу")
# else:
#     print("праве плече знаходиться лівіше за ліву стопу")
#
# # чи справді праве плече знаходиться вище за ліву стопу
# if y_right_shoulder < y_left_foot:
#     print("праве плече знаходиться вище за ліву стопу")
# else:
#     print("праве плече знаходиться нижче за ліву стопу")
#
# cv2.imshow('original', img)
# cv2.imshow('result', res_img)
cv2.waitKey(0)
cv2.destroyAllWindows()