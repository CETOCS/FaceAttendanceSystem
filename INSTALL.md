# 人脸识别考勤系统安装说明

## 安装依赖
在安装本系统之前，请确保已经安装了以下软件：

### 1. 安装CMake (Windows用户)
- 访问 https://cmake.org/download/ 下载并安装CMake
- 安装时请确保选择 "Add CMake to system PATH" 选项

### 2. 安装Visual Studio Build Tools (Windows用户)
- 下载并安装 Microsoft C++ Build Tools
- 或安装 Visual Studio Community (包含必要的C++组件)

### 3. 安装Python依赖
运行以下命令安装依赖：

```
pip install opencv-python face-recognition numpy pandas pygame pillow
```

如果遇到dlib安装问题，可以尝试以下替代方法：

```
pip install https://pypi.python.org/packages/da/06/bd3e241c4eb0a662914b3b4875fc52dd176a9db0d4a2c915ac2ad8800e9dc/dlib-19.24.1-cp312-cp312-win_amd64.whl#md5=b731e6d2e44d9e9a3e3b7c5e4e7a4c2e
```

或者使用conda安装：
```
conda install -c conda-forge dlib
```

## 如何运行系统
安装完所有依赖后，在项目根目录执行：
```
python main.py
```

## 系统功能
1. 人脸注册：输入姓名并拍摄3张照片进行注册
2. 实时考勤：开启摄像头进行人脸识别和考勤记录
3. 生成考勤表：导出Excel格式的考勤记录