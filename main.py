import cv2
import face_recognition
import numpy as np
import os
import pandas as pd
import pygame
import time
from datetime import datetime
import pickle


class FaceAttendanceSystem:
    def __init__(self):
        # 初始化pygame
        pygame.init()

        # 配置路径
        self.images_path = "images"
        self.data_path = "data"
        self.attendance_path = "attendance"
        
        # 创建必要的目录
        os.makedirs(self.images_path, exist_ok=True)
        os.makedirs(self.data_path, exist_ok=True)
        os.makedirs(self.attendance_path, exist_ok=True)
        
        # 存储已知人脸编码和姓名
        self.known_face_encodings = []
        self.known_face_names = []
        
        # 考勤记录字典 {姓名: 签到时间}
        self.attendance_records = {}
        self.signed_names = set()
        
        # 加载已保存的人脸数据
        self.load_known_faces()

        # 按钮固定化，避免每帧重建导致点击需要两次
        self.register_button = pygame.Rect(300, 200, 200, 50)
        self.recognize_button = pygame.Rect(300, 270, 200, 50)
        self.excel_button = pygame.Rect(300, 340, 200, 50)
        self.delete_button = pygame.Rect(300, 410, 200, 50)
        
        # 创建主窗口
        self.screen = pygame.display.set_mode((800, 600))
        pygame.display.set_caption("人脸识别考勤系统")
        self.clock = pygame.time.Clock()

        # 人脸阈值
        self.face_distance_threshold = 0.45

        # 字体
        self.font = pygame.font.Font("msyh.ttc", 24)
        self.title_font = pygame.font.Font("msyh.ttc", 36)
        
        # 状态
        self.mode = "main"  # main, register, recognize
        self.register_name = ""
        self.register_count = 0
        self.cap = None
        self.recognizing = False
        self.current_camera_frame = None
        self.current_frame = None
        self.delete_input_name = ""
        self._temp_image_paths = []
        self._temp_encodings = []
        self.face_locations = None
        pygame.key.set_repeat(400, 50)
        self.face_locations = []
        self.recognized_names = []
        self.scroll_y = 0  # 滚动偏移量
        self.scroll_speed = 30  # 每次滚动的像素
        self.attendance_rect = pygame.Rect(600, 120, 180, 300)  # 显示考勤的窗口区域

        # 输入框状态
        self.input_active = False
        self.cursor_visible = True
        self.cursor_timer = 0
        
    def load_known_faces(self):
        """从文件加载已知的人脸编码和姓名"""
        face_data_path = os.path.join(self.data_path, "face_data.pkl")
        if os.path.exists(face_data_path):
            with open(face_data_path, 'rb') as f:
                data = pickle.load(f)
                self.known_face_encodings = data['encodings']
                self.known_face_names = data['names']
    
    def save_known_faces(self):
        """保存人脸编码和姓名到文件"""
        face_data_path = os.path.join(self.data_path, "face_data.pkl")
        with open(face_data_path, 'wb') as f:
            pickle.dump({
                'encodings': self.known_face_encodings,
                'names': self.known_face_names
            }, f)

    def register_face(self, name):
        # 防止同名重复注册
        if name in self.known_face_names:
            return False, f"{name} 已经注册过，无需重复注册"

        frame = self.current_frame
        if frame is None:
            return False, "摄像头尚未准备好"

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

        if len(face_encodings) != 1:
            return False, "请确保画面中只有一张人脸"

        # 防止同一张脸重复注册
        if self.known_face_encodings:
            distances = face_recognition.face_distance(
                self.known_face_encodings,
                face_encodings[0]
            )
            if np.min(distances) < self.face_distance_threshold:  # 阈值可调
                return False, "该人脸已注册过，请勿重复注册"

        # 保存照片
        face_image_path = os.path.join(
            self.images_path, f"{name}_{self.register_count}.jpg"
        )
        cv2.imwrite(face_image_path, frame)

        # 保存编码到临时列表，只有完成3张后才加入正式列表
        if not hasattr(self, "_temp_encodings"):
            self._temp_encodings = []
            self._temp_image_paths = []

        self._temp_encodings.append(face_encodings[0])
        self._temp_image_paths.append(face_image_path)
        self.register_count += 1

        if self.register_count >= 3:
            # 三张照片采集完成，保存到正式列表
            self.known_face_encodings.extend(self._temp_encodings)
            self.known_face_names.extend([name] * 3)
            self.save_known_faces()

            # 清空临时存储
            self._temp_encodings = []
            self._temp_image_paths = []
            self.register_count = 0
            return True, f"{name} 注册完成"

        return True, f"已采集 {self.register_count}/3 张照片"

    def cancel_registration(self):
        """如果注册中途取消或未完成3张照片，删除已拍摄照片"""
        if hasattr(self, "_temp_image_paths"):
            for path in self._temp_image_paths:
                if os.path.exists(path):
                    os.remove(path)
            self._temp_encodings = []
            self._temp_image_paths = []
            self.register_count = 0

    def recognize_faces(self):
        """识别人脸并记录考勤"""
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)

        ret, frame = self.cap.read()
        if not ret:
            return [], [], None
        
        # 调整图像大小以提高处理速度
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        
        # 查找人脸
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
        
        recognized_names = []
        for face_encoding in face_encodings:
            # 比较人脸
            matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding)
            name = "未知"
            
            # 计算人脸距离
            face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
            
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = self.known_face_names[best_match_index]

                    # ===== 防止重复签到 =====
                    if name not in self.signed_names:
                        current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        self.attendance_records[name] = current_time
                        self.signed_names.add(name)
                        print(f"【签到成功】{name}")
                        print(f"考勤记录: {name} 在 {current_time} 签到")
                    else:
                        print(f"【已签到】{name}")
            
            recognized_names.append(name)
        
        return recognized_names, face_locations, frame

    def save_attendance_to_excel(self):
        """保存所有注册人员的考勤记录到Excel，未签到的排在前面"""

        if not self.known_face_names:
            print("还没有注册任何人")
            return None

        unsigned_rows = []  # 未签到
        signed_rows = []  # 已签到

        # ⚠ 去重，防止同名（虽然你已经做了防重）
        all_names = sorted(set(self.known_face_names))

        for name in all_names:
            if name in self.attendance_records:
                # 已签到
                signed_rows.append({
                    "姓名": name,
                    "签到状态": "已签到",
                    "签到时间": self.attendance_records[name]
                })
            else:
                # 未签到
                unsigned_rows.append({
                    "姓名": name,
                    "签到状态": "未签到",
                    "签到时间": ""
                })

        # 未签到在前，已签到在后
        all_rows = unsigned_rows + signed_rows

        df = pd.DataFrame(all_rows)

        excel_path = os.path.join(
            self.attendance_path,
            f"考勤记录_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        )

        df.to_excel(excel_path, index=False)

        print(f"考勤记录已保存到: {excel_path}")
        return excel_path

    def get_camera_surface_scaled(self, size):
        """
        将 current_frame 转换为 pygame surface，并缩放到指定 size
        """
        if self.current_frame is None:
            return None

        frame = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, size)
        surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        return surface

    def draw_main_menu(self):
        """绘制主菜单"""
        self.screen.fill((240, 240, 240))

        # 标题
        title = self.title_font.render("人脸识别考勤系统", True, (0, 0, 0))
        self.screen.blit(title, (800//2 - title.get_width()//2, 50))

        # 按钮
        button_width, button_height = 200, 50
        button_y_start = 200
        button_spacing = 20

        # 注册人脸按钮
        register_button = pygame.Rect(800//2 - button_width//2, button_y_start, button_width, button_height)
        pygame.draw.rect(self.screen, (0, 100, 200), register_button)
        register_text = self.font.render("注册人脸", True, (255, 255, 255))
        self.screen.blit(register_text, (800//2 - register_text.get_width()//2,
                                         button_y_start + button_height//2 - register_text.get_height()//2))

        # 开始考勤按钮
        recognize_button = pygame.Rect(800//2 - button_width//2, button_y_start + button_height + button_spacing, button_width, button_height)
        pygame.draw.rect(self.screen, (0, 150, 0), recognize_button)
        recognize_text = self.font.render("开始考勤识别", True, (255, 255, 255))
        self.screen.blit(recognize_text, (800//2 - recognize_text.get_width()//2,
                                          button_y_start + button_height + button_spacing + button_height//2 - recognize_text.get_height()//2))

        # 生成考勤表按钮
        excel_button = pygame.Rect(800//2 - button_width//2, button_y_start + 2*(button_height + button_spacing), button_width, button_height)
        pygame.draw.rect(self.screen, (200, 100, 0), excel_button)
        excel_text = self.font.render("生成考勤表", True, (255, 255, 255))
        self.screen.blit(excel_text, (800//2 - excel_text.get_width()//2,
                                      button_y_start + 2*(button_height + button_spacing) + button_height//2 - excel_text.get_height()//2))

        # 删除数据按钮
        delete_button = pygame.Rect(800 // 2 - button_width // 2, button_y_start + 3 * (button_height + button_spacing),
                                    button_width, button_height)
        pygame.draw.rect(self.screen, (200, 0, 0), delete_button)
        delete_text = self.font.render("删除数据", True, (255, 255, 255))
        self.screen.blit(delete_text, (800 // 2 - delete_text.get_width() // 2,
                                       button_y_start + 3 * (
                                                   button_height + button_spacing) + button_height // 2 - delete_text.get_height() // 2))

        # 显示已注册人数
        registered_count = len(set(self.known_face_names))  # 使用set去重
        count_text = self.font.render(f"已注册人数: {registered_count}", True, (0, 0, 0))
        self.screen.blit(count_text, (50, 500))

        # 考勤人数
        attendance_count = len(self.attendance_records)
        attendance_text = self.font.render(f"已签到人数: {attendance_count}", True, (0, 0, 0))
        self.screen.blit(attendance_text, (50, 530))

        return register_button, recognize_button, excel_button, delete_button
    
    def draw_register_screen(self):
        """绘制注册界面"""
        self.screen.fill((240, 240, 240))
        
        title = self.title_font.render("人脸注册", True, (0, 0, 0))
        screen_width = self.screen.get_width()
        self.screen.blit(title, (screen_width//2 - title.get_width()//2, 50))
        
        # 显示输入框
        input_box = pygame.Rect(250, 150, 300, 40)
        # pygame.draw.rect(self.screen, (255, 255, 255), input_box, 2)
        pygame.draw.rect(self.screen, (255, 255, 255), input_box)
        pygame.draw.rect(self.screen, (0, 0, 0), input_box, 2)
        
        name_surface = self.font.render(self.register_name, True, (0, 0, 0))

        text_x = input_box.x + 5
        text_y = input_box.centery - name_surface.get_height() // 2

        self.screen.blit(name_surface, (text_x, text_y))

        if self.input_active and self.cursor_visible:
            cursor_x = text_x + name_surface.get_width() + 2
            cursor_y = text_y
            cursor_height = name_surface.get_height()
            pygame.draw.line(
                self.screen,
                (0, 0, 0),
                (cursor_x, cursor_y),
                (cursor_x, cursor_y + cursor_height),
                2
            )
        # 输入提示
        prompt_text = self.font.render("请输入姓名:", True, (0, 0, 0))
        self.screen.blit(prompt_text, (input_box.x - 150, input_box.y))
        
        # 按钮
        button_width, button_height = 100, 40
        capture_button = pygame.Rect(350, 220, button_width, button_height)
        pygame.draw.rect(self.screen, (0, 150, 0), capture_button)
        capture_text = self.font.render("拍照", True, (255, 255, 255))
        self.screen.blit(capture_text, (capture_button.x + button_width//2 - capture_text.get_width()//2, 
                                        capture_button.y + button_height//2 - capture_text.get_height()//2))
        
        back_button = pygame.Rect(350, 280, button_width, button_height)
        pygame.draw.rect(self.screen, (150, 0, 0), back_button)
        back_text = self.font.render("返回", True, (255, 255, 255))
        self.screen.blit(back_text, (back_button.x + back_button.width//2 - back_text.get_width()//2, 
                                     back_button.y + back_button.height//2 - back_text.get_height()//2))

        # 摄像头画面区域
        camera_rect = pygame.Rect(240, 320, 320, 240)
        pygame.draw.rect(self.screen, (0, 0, 0), camera_rect, 2)

        camera_surface = self.get_camera_surface_scaled(camera_rect.size)
        if camera_surface:
            self.screen.blit(camera_surface, camera_rect.topleft)

        # 显示状态信息
        status_y = 350
        if self.register_count > 0:
            status_text = self.font.render(f"已保存 {self.register_count}/3 张照片", True, (0, 100, 0))
            self.screen.blit(status_text, (800//2 - status_text.get_width()//2, status_y))
        
        return input_box, capture_button, back_button
    
    def draw_recognize_screen(self):
        """绘制识别界面"""
        global camera_surface
        self.screen.fill((240, 240, 240))
        
        title = self.title_font.render("考勤识别中...", True, (0, 0, 0))
        self.screen.blit(title, (800//2 - title.get_width()//2, 50))
        
        # 显示当前考勤列表
        # 考勤名单滚动窗口
        attendance_title = self.font.render("已打卡", True, (0, 0, 0))
        self.screen.blit(attendance_title, (self.attendance_rect.x, self.attendance_rect.y - 30))

        # 创建滚动用的Surface
        attendance_surface = pygame.Surface(
            (self.attendance_rect.width, max(len(self.attendance_records) * 30, self.attendance_rect.height)))
        attendance_surface.fill((220, 220, 220))  # 背景色

        # 绘制名字
        y_pos = 0
        for name, time_str in self.attendance_records.items():
            record_text = self.font.render(f"{name}", True, (0, 100, 0))
            attendance_surface.blit(record_text, (5, y_pos))
            y_pos += 30

        # 绘制滚动窗口边框
        pygame.draw.rect(self.screen, (0, 0, 0), self.attendance_rect, 2)

        # blit到主屏幕，只显示矩形区域部分
        self.screen.blit(attendance_surface, self.attendance_rect.topleft,
                         area=pygame.Rect(0, self.scroll_y, self.attendance_rect.width, self.attendance_rect.height))

        # 提示文字
        hint_text = self.font.render("摄像头正在识别中...", True, (0, 0, 0))
        self.screen.blit(hint_text, (800//2 - hint_text.get_width()//2, 400))

        # 摄像头显示区
        camera_rect = pygame.Rect(240, 120, 320, 240)
        pygame.draw.rect(self.screen, (0, 0, 0), camera_rect, 2)
        camera_surface = self.get_camera_surface_scaled(camera_rect.size)
        if camera_surface:
            self.screen.blit(camera_surface, camera_rect.topleft)

        if camera_surface and self.recognized_names:
            # small_frame 是原图的 1/4，所以放大 4 倍
            scale = 4
            for (top, right, bottom, left), name in zip(self.face_locations, self.recognized_names):
                top *= scale
                right *= scale
                bottom *= scale
                left *= scale
                # 画人脸框
                pygame.draw.rect(
                    camera_surface,
                    (0, 255, 0),
                    (left, top, right - left, bottom - top),
                    2
                )
                # 画名字
                name_text = self.font.render(name, True, (0, 255, 0))
                camera_surface.blit(name_text, (left, top - 25))

        # 停止按钮
        button_width, button_height = 100, 40
        stop_button = pygame.Rect(350, 520, button_width, button_height)
        pygame.draw.rect(self.screen, (150, 0, 0), stop_button)
        stop_text = self.font.render("停止", True, (255, 255, 255))
        self.screen.blit(stop_text, (stop_button.x + button_width//2 - stop_text.get_width()//2, 
                                     stop_button.y + button_height//2 - stop_text.get_height()//2))
        
        return stop_button

    def draw_delete_screen(self):
        """绘制删除数据界面"""
        self.screen.fill((240, 240, 240))
        title = self.title_font.render("删除数据", True, (0, 0, 0))
        self.screen.blit(title, (400 - title.get_width() // 2, 50))

        # 输入框
        input_box = pygame.Rect(350, 150, 300, 40)
        pygame.draw.rect(self.screen, (255, 255, 255), input_box)
        pygame.draw.rect(self.screen, (0, 0, 0), input_box, 2)
        name_surface = self.font.render(self.delete_input_name, True, (0, 0, 0))
        self.screen.blit(name_surface, (input_box.x + 5, input_box.centery - name_surface.get_height() // 2))

        prompt_text = self.font.render("输入姓名（留空删除全部）:", True, (0, 0, 0))
        self.screen.blit(prompt_text, (input_box.x - 320, input_box.y))

        # 光标设置
        if self.input_active and self.cursor_visible:
            cursor_x = input_box.x + 5 + name_surface.get_width() + 2
            cursor_y = input_box.centery - name_surface.get_height() // 2
            cursor_height = name_surface.get_height()
            pygame.draw.line(
                self.screen,
                (0, 0, 0),
                (cursor_x, cursor_y),
                (cursor_x, cursor_y + cursor_height),
                2
            )

        # 按钮
        button_width, button_height = 100, 40
        confirm_button = pygame.Rect(250, 220, button_width, button_height)
        pygame.draw.rect(self.screen, (0, 150, 0), confirm_button)
        confirm_text = self.font.render("确认", True, (255, 255, 255))
        self.screen.blit(confirm_text, (confirm_button.x + button_width // 2 - confirm_text.get_width() // 2,
                                        confirm_button.y + button_height // 2 - confirm_text.get_height() // 2))

        back_button = pygame.Rect(400, 220, button_width, button_height)
        pygame.draw.rect(self.screen, (150, 0, 0), back_button)
        back_text = self.font.render("返回", True, (255, 255, 255))
        self.screen.blit(back_text, (back_button.x + button_width // 2 - back_text.get_width() // 2,
                                     back_button.y + button_height // 2 - back_text.get_height() // 2))

        return input_box, confirm_button, back_button

    def delete_data(self, name=None):
        if name:  # 删除指定的人
            indices_to_remove = [i for i, n in enumerate(self.known_face_names) if n == name]
            if not indices_to_remove:
                print(f"{name} 不存在")
                return False
            for i in sorted(indices_to_remove, reverse=True):
                del self.known_face_names[i]
                del self.known_face_encodings[i]
            # 删除对应照片
            for file in os.listdir(self.images_path):
                if file.startswith(name + "_"):
                    os.remove(os.path.join(self.images_path, file))
            print(f"{name} 的数据已删除")
        else:  # 删除全部
            self.known_face_names.clear()
            self.known_face_encodings.clear()
            for file in os.listdir(self.images_path):
                os.remove(os.path.join(self.images_path, file))
            print("所有人脸数据已删除")

        self.save_known_faces()
        return True

    def run(self):
        """运行主程序"""
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    if self.mode == "register":
                        self.cancel_registration()
                    running = False

                if event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 4:  # 鼠标滚轮向上
                        self.scroll_y = max(self.scroll_y - self.scroll_speed, 0)
                    elif event.button == 5:  # 鼠标滚轮向下
                        # 最大滚动长度 = Surface高度 - 显示窗口高度
                        max_scroll = max(len(self.attendance_records) * 30 - self.attendance_rect.height, 0)
                        self.scroll_y = min(self.scroll_y + self.scroll_speed, max_scroll)
                    if self.mode == "main":
                        register_button, recognize_button, excel_button, delete_button = self.draw_main_menu()
                        if register_button.collidepoint(event.pos):
                            self.mode = "register"
                            self.register_name = ""
                            # 打开摄像头
                            if self.cap is None:
                                self.cap = cv2.VideoCapture(0)

                        elif recognize_button.collidepoint(event.pos):
                            self.mode = "recognize"
                            self.recognizing = True
                            self.attendance_records.clear()
                            self.signed_names.clear()
                            # 打开摄像头
                            if self.cap is None:
                                self.cap = cv2.VideoCapture(0)

                        elif excel_button.collidepoint(event.pos):
                            self.save_attendance_to_excel()

                        elif delete_button.collidepoint(event.pos):
                            # 切换到删除界面前释放摄像头
                            if self.cap:
                                self.cap.release()
                                self.cap = None
                            self.mode = "delete"
                            self.delete_input_name = ""

                    elif self.mode == "register":
                        input_box, capture_button, back_button = self.draw_register_screen()
                        
                        if input_box.collidepoint(event.pos):
                            # 这里简化处理，实际应处理文本选择
                            self.input_active = True
                        else:
                            self.input_active = False
                        if capture_button.collidepoint(event.pos):
                            if self.register_name.strip() != "":
                                success, message = self.register_face(self.register_name)
                                print(message)  # 在控制台输出信息
                        elif back_button.collidepoint(event.pos):
                            self.cancel_registration()

                            self.mode = "main"
                            self.register_count = 0  # 重置计数器
                    
                    elif self.mode == "recognize":
                        stop_button = self.draw_recognize_screen()
                        
                        if stop_button.collidepoint(event.pos):
                            self.recognizing = False
                            self.mode = "main"
                            if self.cap:
                                self.cap.release()
                                self.cap = None
                    elif self.mode == "delete":
                        input_box, confirm_button, back_button = self.draw_delete_screen()

                        if input_box.collidepoint(event.pos):
                            self.input_active = True
                        else:
                            self.input_active = False
                        # 立即刷新界面
                        self.draw_delete_screen()
                        pygame.display.flip()
                        if confirm_button.collidepoint(event.pos):
                            self.delete_data(self.delete_input_name.strip() or None)
                            self.mode = "main"
                            self.delete_input_name = ""  # 重置输入框
                        elif back_button.collidepoint(event.pos):
                            self.mode = "main"
                            self.delete_input_name = ""

                if event.type == pygame.KEYDOWN:
                    # 注册模式输入
                    if self.mode == "register" and self.input_active:
                        if event.key == pygame.K_BACKSPACE:
                            self.register_name = self.register_name[:-1]
                        elif event.key == pygame.K_RETURN:
                            self.input_active = False
                        else:
                            if len(self.register_name) < 20:
                                if event.unicode.isascii and event.unicode.isprintable():
                                    self.register_name += event.unicode

                    # 删除数据模式输入
                    elif self.mode == "delete" and self.input_active:
                        if event.key == pygame.K_BACKSPACE:
                            self.delete_input_name = self.delete_input_name[:-1]
                        elif event.key == pygame.K_RETURN:
                            self.input_active = False
                        else:
                            if len(self.delete_input_name) < 20:
                                if event.unicode.isascii and event.unicode.isprintable():
                                    self.delete_input_name += event.unicode

            # 注册模式：只更新摄像头画面（不做人脸识别）
            if self.mode == "register":
                if self.cap:
                    ret, frame = self.cap.read()
                    if ret:
                        self.current_frame = frame

            if self.mode == "recognize" and self.recognizing:
                if self.cap:
                    recognized_names, face_locations, frame = self.recognize_faces()
                    self.current_frame = frame
                    self.face_locations = face_locations
                    self.recognized_names = recognized_names

                    # 在控制台输出识别结果
                    if recognized_names:
                        for name in recognized_names:
                            if name != "未知":
                                print(f"识别到: {name}")
            
            # 绘制界面
            if self.mode == "main":
                self.draw_main_menu()
            elif self.mode == "register":
                self.draw_register_screen()
            elif self.mode == "recognize":
                self.draw_recognize_screen()
            elif self.mode == "delete":
                self.draw_delete_screen()
            
            pygame.display.flip()
            self.clock.tick(30)

            # 光标闪烁计时
            self.cursor_timer += self.clock.get_time()
            if self.cursor_timer >= 500:
                self.cursor_visible = not self.cursor_visible
                self.cursor_timer = 0

        # 退出时释放资源
        if self.cap:
            self.cap.release()
        pygame.quit()


if __name__ == "__main__":
    system = FaceAttendanceSystem()
    system.run()
