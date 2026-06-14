"""
config.py
Cấu hình chung cho IRS-RL demo.
"""

HOSTS = [
    "Admin_PC",
    "Teacher_PC",
    "Student_PC1",
    "Student_PC2",
    "File_Server",
    "Web_Server",
]

# Đường dẫn đến model đã train — đặt file best_model.zip cùng thư mục với app.py
# hoặc sửa đường dẫn tuyệt đối nếu cần
MODEL_PATH = "best_model.zip"
