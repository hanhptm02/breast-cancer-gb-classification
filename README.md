# Phân loại Ung thư vú bằng Gradient Boosting (Breast Cancer Classification)

Dự án Machine Learning xây dựng mô hình phân loại nhị phân (Binary Classification) nhằm dự đoán khối u vú là **ác tính (Malignant)** hay **lành tính (Benign)** sử dụng thuật toán **Gradient Boosting Classifier**.

---

## 1. Bộ dữ liệu (Dataset)

- **Nguồn dữ liệu:** `load_breast_cancer` từ thư viện `scikit-learn` (Breast Cancer Wisconsin Diagnostic Dataset).
- **Kích thước:** `569` mẫu (samples) và `31` cột (`30` đặc trưng số kiểu `float64` + `1` cột nhãn mục tiêu `target` kiểu `int64`).
- **Giá trị thiếu (Missing Values):** Không có (`569 non-null` trên toàn bộ 31 cột).
- **Phân phối nhãn mục tiêu (`target`):**
  - `1` (**Benign** - Lành tính): `357` mẫu (~62.7%)
  - `0` (**Malignant** - Ác tính): `212` mẫu (~37.3%)

### Mô tả các đặc trưng (Features Description)

`30` đặc trưng đầu vào được tính toán từ ảnh số hóa của mẫu chọc hút kim nhỏ (Fine Needle Aspirate - FNA) khối u vú, mô tả đặc điểm của **nhân tế bào (cell nuclei)**. Mỗi trong `10` thuộc tính cơ bản dưới đây được tính theo **3 nhóm giá trị** (`mean`, `error`, `worst`), tạo thành `10 × 3 = 30` cột:

1. **10 thuộc tính cơ bản (Base Features):**
   - `radius`: Bán kính (khoảng cách trung bình từ tâm đến các điểm trên đường biên).
   - `texture`: Kết cấu / độ nhám (độ lệch chuẩn của giá trị mức xám).
   - `perimeter`: Chu vi của nhân tế bào.
   - `area`: Diện tích của nhân tế bào.
   - `smoothness`: Độ trơn láng (mức biến thiên cục bộ của độ dài bán kính).
   - `compactness`: Độ đặc / độ nén (`perimeter² / area - 1.0`).
   - `concavity`: Độ lõm (mức độ nghiêm trọng của các phần lõm trên đường biên).
   - `concave points`: Số lượng phần lõm trên đường biên.
   - `symmetry`: Tính đối xứng của nhân tế bào.
   - `fractal dimension`: Chiều fractal (độ phức tạp của đường biên, xấp xỉ theo `coastline approximation - 1`).

2. **3 nhóm thống kê tương ứng:**
   - **`mean ...`** (`10` cột): Giá trị trung bình (ví dụ: `mean radius`, `mean texture`, ..., `mean fractal dimension`).
   - **`... error`** (`10` cột): Sai số chuẩn (ví dụ: `radius error`, `texture error`, ..., `fractal dimension error`).
   - **`worst ...`** (`10` cột): Giá trị lớn nhất / tệ nhất — trung bình của 3 giá trị lớn nhất (ví dụ: `worst radius`, `worst texture`, ..., `worst fractal dimension`).

---

## 2. Thư viện sử dụng (Tech Stack & Libraries)

| Thư viện                 | Vai trò trong dự án                                                                                                                                                                                                         |
| :------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`scikit-learn`** | Tải dữ liệu (`load_breast_cancer`), chia tập dữ liệu (`train_test_split`), xây dựng mô hình (`GradientBoostingClassifier`), và đánh giá mô hình (`classification_report`, `ConfusionMatrixDisplay`). |
| **`pandas`**       | Lưu trữ và khám phá dữ liệu dạng bảng (`DataFrame`) thông qua `load_breast_cancer(as_frame=True).frame`.                                                                                                         |
| **`matplotlib`**   | Hỗ trợ hiển thị biểu đồ ma trận nhầm lẫn từ `ConfusionMatrixDisplay`.                                                                                                                                             |

---

## 3. Quy trình thực hiện (ML Pipeline / Methodology)

1. **Khám phá dữ liệu (EDA):**
   - Kiểm tra 5 dòng đầu (`df.head(5)`), kích thước (`df.shape`), kiểu dữ liệu và giá trị thiếu (`df.info()`), thống kê mô tả (`df.describe()`), và phân phối nhãn mục tiêu (`df["target"].value_counts()`).
2. **Tách đặc trưng & Chia dữ liệu (Data Splitting):**
   - Tách biến đầu vào `X = df.drop(columns="target")` và biến mục tiêu `y = df["target"]`.
   - Chia tập Train / Test theo tỷ lệ `80% / 20%` (`test_size=0.2`, `random_state=42`) kết hợp `stratify=y` để giữ nguyên tỷ lệ giữa 2 lớp trên cả tập Train (`455` mẫu) và tập Test (`114` mẫu).
3. **Khởi tạo & Huấn luyện mô hình (Model Training):**
   - **Lý do lựa chọn `GradientBoostingClassifier`:**
     - **Hiệu quả cao trên dữ liệu dạng bảng (Tabular Data):** Tập dữ liệu gồm `30` đặc trưng số với kích thước nhỏ (`569` mẫu). Các mô hình dựa trên cây (Tree-based) như Gradient Boosting hoạt động rất tốt trên dữ liệu bảng và **không yêu cầu chuẩn hóa thang đo (Feature Scaling)** như SVM hay Logistic Regression.
     - **Học được quan hệ phi tuyến & giảm sai số tuần tự:** Bằng cách xây dựng tuần tự nhiều cây quyết định nông để sửa lỗi của các cây trước đó, mô hình nắm bắt tốt sự tương tác phức tạp giữa các đặc trưng hình thái nhân tế bào (`radius`, `concavity`, `perimeter`...).
     - **Kiểm soát Overfitting tốt trên tập dữ liệu nhỏ:** Kết hợp cây nông (`max_depth=3`) với tốc độ học vừa phải (`learning_rate=0.1`) giúp mô hình khái quát hóa tốt trên `455` mẫu huấn luyện.
   - **Cấu hình siêu tham số (Hyperparameters):**
     - `n_estimators=100` (số lượng cây)
     - `learning_rate=0.1` (tốc độ học)
     - `max_depth=3` (độ sâu tối đa của mỗi cây)
     - `random_state=42` (đảm bảo tính tái lập)
   - Huấn luyện mô hình trên tập `X_train`, `y_train` bằng `gb_clf.fit(X_train, y_train)`.
4. **Dự đoán & Đánh giá (Prediction & Evaluation):**
   - Sinh dự đoán trên tập Test (`y_pred = gb_clf.predict(X_test)`).
   - Trực quan hóa **Confusion Matrix (Ma trận nhầm lẫn)** bằng `ConfusionMatrixDisplay.from_predictions` và in báo cáo chi tiết bằng `classification_report`.

---

## 4. Kết quả đánh giá (Evaluation & Results)

Kết quả trên tập Test (`114` mẫu):

| Lớp (Class)                            | Precision |  Recall  |      F1-Score      | Support |
| :-------------------------------------- | :-------: | :------: | :----------------: | :-----: |
| **`malignant (0)`** (Ác tính) | `0.97` | `0.90` |      `0.94`      | `42` |
| **`benign (1)`** (Lành tính)  | `0.95` | `0.99` |      `0.97`      | `72` |
| **Accuracy**                      |          |          | **`0.96`** | `114` |
| **Macro Avg**                     | `0.96` | `0.95` |      `0.95`      | `114` |
| **Weighted Avg**                  | `0.96` | `0.96` |      `0.96`      | `114` |

### Ý nghĩa kết quả

- Mô hình đạt độ chính xác tổng thể (**Accuracy**) là **`96%`** trên tập Test.
- Lớp **`benign (1)`** đạt **Recall `0.99`**, cho thấy khả năng nhận diện ca lành tính rất tốt.
- Lớp **`malignant (0)`** đạt **Precision `0.97`** và **Recall `0.90`** (`42` mẫu). Trong bối cảnh bài toán y tế, Recall `0.90` đồng nghĩa vẫn còn khoảng 10% ca ác tính bị dự đoán nhầm thành lành tính (**False Negative** — bỏ sót ca bệnh), đây là chỉ số cần ưu tiên tối ưu thêm (ví dụ điều chỉnh ngưỡng quyết định hoặc tinh chỉnh siêu tham số) nếu triển khai thực tế.

---

## 5. Hướng dẫn chạy dự án (How to Run)

1. **Cài đặt các thư viện cần thiết:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Mở và chạy notebook:**
   - Mở file `notebook.ipynb` bằng **VS Code / Antigravity** hoặc chạy lệnh:
     ```bash
     jupyter notebook notebook.ipynb
     ```
   - Chọn **Run All** (hoặc **Restart & Run All**) để thực thi toàn bộ các cell từ trên xuống dưới.

---

## 6. Thông tin tác giả (Author & Metadata)

- **Tác giả:** Hanhptm02
- **Cập nhật gần nhất:** `2026-12-26`

---

## 7. Tuyên bố miễn trừ trách nhiệm (Disclaimer)

> Dự án này được thực hiện nhằm mục đích **học tập và nghiên cứu** thuật toán Machine Learning. Kết quả từ mô hình **không thay thế** cho chẩn đoán hoặc tư vấn y khoa chuyên nghiệp.
