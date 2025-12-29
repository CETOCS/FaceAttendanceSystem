import sys
import os

def check_dependencies():
    """检查所有依赖是否安装"""
    missing_deps = []
    
    # 检查基本依赖
    try:
        import pygame
    except ImportError:
        missing_deps.append("pygame")
    
    try:
        import cv2
    except ImportError:
        missing_deps.append("opencv-python")
    
    try:
        import numpy
    except ImportError:
        missing_deps.append("numpy")
    
    try:
        import pandas
    except ImportError:
        missing_deps.append("pandas")
    
    try:
        import pickle
    except ImportError:
        missing_deps.append("pickle - Python标准库")
    
    # 尝试导入face_recognition (这是最可能出问题的)
    try:
        import face_recognition
    except ImportError:
        missing_deps.append("face-recognition")
    
    return missing_deps

def main():
    print("人脸识别考勤系统 - 依赖检查")
    print("="*40)
    
    missing_deps = check_dependencies()
    
    if missing_deps:
        print("发现缺失的依赖:")
        for dep in missing_deps:
            print(f"  - {dep}")
        print("\n请运行以下命令安装缺失的依赖:")
        print("  pip install opencv-python face-recognition numpy pandas pygame pillow")
        print("\n注意: face-recognition依赖于dlib，这可能需要额外的系统配置。")
        print("如果无法安装face-recognition，您可以尝试使用替代方案或手动安装dlib。")
        return False
    else:
        print("所有依赖均已正确安装!")
        
        # 测试基本功能
        print("\n正在测试基本功能...")
        try:
            import pygame
            pygame.init()
            screen = pygame.display.set_mode((400, 300))
            pygame.display.quit()
            print("  ✓ pygame 工作正常")
        except Exception as e:
            print(f"  ✗ pygame 测试失败: {e}")
            return False
            
        try:
            import cv2
            cap = cv2.VideoCapture(0)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    print("  ✓ 摄像头工作正常")
                else:
                    print("  ⚠ 摄像头访问失败，但仍可继续")
            else:
                print("  ⚠ 无法打开摄像头，但仍可继续")
            cap.release()
        except Exception as e:
            print(f"  ⚠ 摄像头测试失败: {e}，但仍可继续")
            
        try:
            import face_recognition
            print("  ✓ face_recognition 工作正常")
        except Exception as e:
            print(f"  ✗ face_recognition 测试失败: {e}")
            return False
        
        print("\n所有测试通过！系统可以正常运行。")
        print("\n运行系统的方法：")
        print("  python main.py")
        return True

if __name__ == "__main__":
    success = main()
    if not success:
        print("\n系统无法正常运行，请按照INSTALL.md中的说明解决问题。")
        sys.exit(1)
    else:
        print("\n系统已准备就绪！")