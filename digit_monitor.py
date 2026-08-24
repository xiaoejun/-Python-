# -*- coding: utf-8 -*-
"""
自定义数字识别工具
功能：
1. 监控屏幕上一个区域内数字，自定义分组及长度
2. OCR 识别每组数字。
3. 只要任意一组包含连续的目标数字，就停止自动点击并弹窗让你决定。
4. 如果没有检测到目标数字，等待指定秒数后点击指定位置，然后继续循环。

第一次运行可交互设置坐标，配置会保存到 monitor_config.json。
"""

import json
import os
import re
import time
import random
import tkinter as tk
from tkinter import messagebox

import cv2
import numpy as np
import pyautogui
import pytesseract
from PIL import Image

# ====================== 自定义参数 ======================

# 每次检测到没有目标数字后，随机生成等待时间的范围，单位：秒
SLEEP_DELAY_SECONDS_MIN = 2.0
SLEEP_DELAY_SECONDS_MAX = 5.0

# 点击后多久再进行下一次识别（给页面刷新留时间），单位：秒
AFTER_CLICK_WAIT_SECONDS = 1.0

# OCR 两次结果之间的额外等待；通常 0 即可
EXTRA_SCAN_DELAY_SECONDS = 0.0

# 每组数字的长度
DIGITS_PER_GROUP = 8

# 布局固定：ROWS行*COLS列
ROWS = 2
COLS = 3

# 是否每次都在控制台打印识别结果
PRINT_RESULTS = True

# 需要识别的数字串
TARGET_NUMBER = []

# Tesseract 安装路径。
# 代码里采用默认路径：
# r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# 如果代码报错，请修改至你的电脑中Tesseract的实际安装路径，或者把 Tesseract 安装目录加入系统 PATH。
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

CONFIG_FILE = "monitor_config.json"
# =====================================================


def get_pos(prompt):
    input(prompt + " 然后按 Enter（鼠标不要移动）。")
    return pyautogui.position()


def setup_config():
    print("\n========== 首次设置 ==========")
    print("请确保目标窗口已经显示在屏幕上。")
    print("建议把窗口放在之后实际使用的位置。\n")

    tl = get_pos("1/4 把鼠标移动到【数字整体区域】的左上角")
    br = get_pos("2/4 把鼠标移动到【数字整体区域】的右下角")
    click = get_pos("3/4 把鼠标移动到【需要自动点击】的位置")

    print("4/4 设置完成。")
    config = {
        "region": {
            "left": min(tl.x, br.x),
            "top": min(tl.y, br.y),
            "width": abs(br.x - tl.x),
            "height": abs(br.y - tl.y),
        },
        "click": {"x": click.x, "y": click.y},
    }

    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print("\n配置已保存到：", os.path.abspath(CONFIG_FILE))
    print("数字区域：", config["region"])
    print("点击位置：", config["click"])
    return config


def load_or_setup():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                config = json.load(f)

            print("发现已有配置：")
            print(config)
            choice = input("直接使用？[Y/n]：").strip().lower()
            if choice not in ("n", "no"):
                return config
        except Exception:
            print("旧配置读取失败，将重新设置。")

    return setup_config()


def preprocess_for_ocr(pil_img):
    """把单个数字框处理成更容易 OCR 的黑白图。"""
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)

    # 放大，提升小数字识别率
    img = cv2.resize(img, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    # 轻微降噪
    img = cv2.GaussianBlur(img, (3, 3), 0)

    # 自适应二值化：兼容浅灰背景、灰色数字、红色数字
    _, img = cv2.threshold(
        img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # 加一点白边，避免边缘数字被误切
    img = cv2.copyMakeBorder(
        img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=0
    )

    return img


def split_cells(pil_img):
    """
    将整体区域均分为 2×3。
    每个格子向内缩一点，减少边框和相邻空白的影响。
    """
    w, h = pil_img.size
    cell_w = w / COLS
    cell_h = h / ROWS

    cells = []
    for r in range(ROWS):
        for c in range(COLS):
            x1 = int(c * cell_w)
            y1 = int(r * cell_h)
            x2 = int((c + 1) * cell_w)
            y2 = int((r + 1) * cell_h)

            # 向内缩 7%，避免识别到圆角边框
            pad_x = int((x2 - x1) * 0.07)
            pad_y = int((y2 - y1) * 0.18)

            crop = pil_img.crop(
                (x1 + pad_x, y1 + pad_y, x2 - pad_x, y2 - pad_y)
            )
            cells.append(crop)

    return cells


def ocr_cell(cell):
    processed = preprocess_for_ocr(cell)

    config = (
        "--oem 3 "
        "--psm 7 "
        "-c tessedit_char_whitelist=0123456789"
    )

    text = pytesseract.image_to_string(
        processed,
        config=config
    )

    digits = "".join(re.findall(r"\d", text))
    return digits


def scan_groups(region):
    screenshot = pyautogui.screenshot(
        region=(
            region["left"],
            region["top"],
            region["width"],
            region["height"],
        )
    )

    cells = split_cells(screenshot)
    groups = [ocr_cell(cell) for cell in cells]
    return groups


def ask_user(found):
    """
    返回：
    click  -> 跳过
    skip   -> 重新识别
    stop   -> 停止程序
    """
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    lines = []
    for index, value in found:
        lines.append(f"第 {index + 1} 组：{value}")

    message = (
        "检测目标数字\n\n"
        + "\n".join(lines)
        + "\n\n请选择下一步："
    )

    result = {"action": "stop"}

    win = tk.Toplevel(root)
    win.title("检测到目标数字")
    win.attributes("-topmost", True)
    win.resizable(False, False)

    label = tk.Label(
        win,
        text=message,
        font=("Microsoft YaHei UI", 12),
        justify="left",
        padx=25,
        pady=20,
    )
    label.pack()

    buttons = tk.Frame(win)
    buttons.pack(pady=(0, 20))

    def choose(action):
        result["action"] = action
        win.destroy()

    tk.Button(
        buttons,
        text="跳过",
        width=18,
        command=lambda: choose("click"),
    ).grid(row=0, column=0, padx=5)

    tk.Button(
        buttons,
        text="重新识别",
        width=18,
        command=lambda: choose("skip"),
    ).grid(row=0, column=1, padx=5)

    tk.Button(
        buttons,
        text="停止程序",
        width=14,
        command=lambda: choose("stop"),
    ).grid(row=0, column=2, padx=5)

    def on_close():
        choose("stop")

    win.protocol("WM_DELETE_WINDOW", on_close)

    # 窗口居中
    win.update_idletasks()
    sw = win.winfo_screenwidth()
    sh = win.winfo_screenheight()
    ww = win.winfo_width()
    wh = win.winfo_height()
    win.geometry(f"+{(sw - ww)//2}+{(sh - wh)//2}")

    win.grab_set()
    root.wait_window(win)
    root.destroy()

    return result["action"]


def validate_groups(groups):
    """
    返回包含目标数字的组
    同时标记 OCR 结果长度不是 8 的情况。
    """
    found = []

    for i, group in enumerate(groups):
        if len(group) != DIGITS_PER_GROUP:
            print(
                f"⚠ 第 {i + 1} 组 OCR 得到 {len(group)} 位：{group!r}，"
                "可能识别不准确。"
            )

        hit = False
        for target in TARGET_NUMBER:
            if target in group:
                hit = True
                break

        if hit:
            found.append((i, group))

    return found

def target_number_input():
    """
    让用户输入需要识别的数字串，并更新 TARGET_NUMBER 列表。
    """
    global TARGET_NUMBER
    user_input = input("请输入需要识别的数字串，多个数字串用空格隔开：")
    TARGET_NUMBER = user_input.split()
    if not TARGET_NUMBER:
        print("你没有输入任何检测目标，程序将使用默认目标 ：1222")
        TARGET_NUMBER = ["1222"]
    print(f"当前待检测目标列表：{TARGET_NUMBER}")
    return TARGET_NUMBER

def get_random_sleep_delay() -> float:
    """
    返回一个随机的等待时间，范围在 SLEEP_DELAY_SECONDS_MIN 和 SLEEP_DELAY_SECONDS_MAX 之间。
    """
    global SLEEP_DELAY_SECONDS_MIN, SLEEP_DELAY_SECONDS_MAX
    if SLEEP_DELAY_SECONDS_MIN > SLEEP_DELAY_SECONDS_MAX:
        SLEEP_DELAY_SECONDS_MIN, SLEEP_DELAY_SECONDS_MAX = SLEEP_DELAY_SECONDS_MAX, SLEEP_DELAY_SECONDS_MIN
    raw = random.uniform(SLEEP_DELAY_SECONDS_MIN, SLEEP_DELAY_SECONDS_MAX)
    return round(raw, 2)



def main():
    global pytesseract

    if TESSERACT_PATH:
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

    print("================================")
    print("       自定义数字识别工具")
    print("      Powered by Xiaoejun")
    print("================================")
    print("安全停止：把鼠标快速移动到屏幕左上角。")
    print("PyAutoGUI 会触发紧急停止。\n")
    TARGET_NUMBER = target_number_input()

    config = load_or_setup()
    region = config["region"]
    click = config["click"]

    print("\n启动程序......\n")

    round_no = 0

    while True:
        round_no += 1

        groups = scan_groups(region)

        if PRINT_RESULTS:
            print(f"\n第 {round_no} 次识别：")
            for r in range(ROWS):
                row = groups[r * COLS:(r + 1) * COLS]
                print(" | ".join(f"{x:8}" for x in row))

        found = validate_groups(groups)

        if found:
            action = ask_user(found)

            if action == "click":
                print("已选择：跳过")
                pyautogui.click(click["x"], click["y"])
                time.sleep(AFTER_CLICK_WAIT_SECONDS)

            elif action == "skip":
                print("已选择：重新识别")
                time.sleep(EXTRA_SCAN_DELAY_SECONDS)

            else:
                print("识别停止。")
                break

        else:
            sleep_delay = get_random_sleep_delay()
            print(
                f"未检测到目标数字，"
                f"{sleep_delay} 秒后点击。"
            )
            time.sleep(sleep_delay)

            # 点击前再扫描一次，避免等待期间数字已经变化
            print("重新校验")
            groups2 = scan_groups(region)
            found2 = validate_groups(groups2)

            if found2:
                action = ask_user(found2)

                if action == "click":
                    pyautogui.click(click["x"], click["y"])
                    time.sleep(AFTER_CLICK_WAIT_SECONDS)
                elif action == "skip":
                    continue
                else:
                    print("识别停止。")
                    break
            else:
                pyautogui.click(click["x"], click["y"])
                print(f"已点击：({click['x']}, {click['y']})")
                time.sleep(AFTER_CLICK_WAIT_SECONDS)

        if EXTRA_SCAN_DELAY_SECONDS > 0:
            time.sleep(EXTRA_SCAN_DELAY_SECONDS)


if __name__ == "__main__":
    try:
        main()
    except pyautogui.FailSafeException:
        print("\n检测到紧急停止：鼠标移动到了屏幕左上角。")
    except KeyboardInterrupt:
        print("\n用户手动停止程序。")
    except pytesseract.TesseractNotFoundError:
        print(
            "\n找不到 Tesseract OCR。\n"
            "请先安装 Tesseract，并把安装目录加入 PATH，"
            "或者在代码顶部填写 TESSERACT_PATH。"
        )
    except Exception as e:
        print("\n程序发生错误：", repr(e))
        input("按 Enter 退出……")
