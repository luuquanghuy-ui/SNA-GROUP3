# E3 – PA2: Representation-based Community Analysis (bản hiệu chỉnh)

## 1. Phạm vi
Giữ Graph A là kiểm tra tính khả thi của dữ liệu tương tác: 224.685 node, 0 cạnh xác thực; neighbor overlap không được phép merge (93/11.826 ID đích, 45/93 khớp split). Không sử dụng `neighbor_edges_honduras_overlap.csv` để thay thế interaction graph. Graph B là similarity-only; không lambda, không equal-edge A–B, không ARI A–B. Bản cũ trong RAR được lưu nguyên trạng. E1 theo báo cáo hiện tại là TwiBot-20, không phải Fox8-23 như dòng mô tả README cũ; kiểm tra lại nguồn huấn luyện theo handoff E1 khi viết báo cáo.

## 2. Pipeline và experiment
Dùng metadata canonical (224.685 tài khoản; 1.866 Bad), E2 MiniLM 384d, trích tweet_branch Linear + LayerNorm + GELU từ checkpoint E1 đã xác minh SHA256, L2 normalize, batched exact cosine search bằng PyTorch, loại self trước top-k, đối xứng hóa union-max với trọng số cosine gốc. Chỉ 46.824 tài khoản có tweet hợp lệ được tham gia tìm kiếm ở B2/B3/S01–S04/R0; giữ 177.861 tài khoản thiếu tweet dưới dạng isolate. Không sử dụng label để chọn cạnh, tham số hoặc phân hoạch.

| Config | Checkpoint/representation | k | threshold | Missing tweet | Trạng thái kiểm chứng trong gói |
|---|---|---:|---:|---|---|
| B1 | E1 gốc 128d | 5 | .90 | Cho tạo cạnh (đối chứng lỗi dữ liệu) | Historical only; optional rerun |
| B2 (main) | E1 gốc 128d | 5 | .90 | Loại trước search | Structure verified |
| B3 | E1 retrained 128d | 5 | .90 | Loại | Blocked: chưa có checkpoint retrained |
| S01 | E1 gốc | 5 | .85 | Loại | Structure verified |
| S02 | E1 gốc | 5 | .95 | Loại | Structure verified |
| S03 | E1 gốc | 3 | .90 | Loại | Structure verified |
| S04 | E1 gốc | 10 | .90 | Loại | Structure verified |
| R0 (optional) | MiniLM 384d, không qua E1 | 5 | .90 | Loại | Chưa chạy; thêm nếu nhóm đồng ý |

B2/S01–S04 dùng chung ranked top-10, lấy prefix và threshold tương ứng. Tie ở biên top-10 phụ thuộc backend; trong tập ứng viên trả về sắp theo cosine và row index. Báo số tie, ghi phiên bản backend và giữ cấu hình giống nhau. Không hứa edge/partition giống hệt giữa CPU/GPU hoặc phiên bản thư viện. B1 không lọc tốn tài nguyên (224k x 224k), nhiều vector giống nhau; kết quả lịch sử chỉ dùng minh họa, không xem là kiểm tra một biến được kiểm soát nếu backend khác. B3 chỉ dùng checkpoint E1 retrained thực sự có provenance; SHA khác không tự chứng minh provenance. Không fallback E2 hoặc E1 gốc. R0 là baseline representation tùy chọn, hữu ích để khảo sát E1 có tạo cấu trúc khác MiniLM nguyên bản hay không, không phải baseline tương tác.

## 3. Đánh giá
Leiden RBConfiguration, resolution=1, seed=42, iterations=-1 trên active nodes; isolate=-1. Tính weighted Q bằng `Graph.modularity(..., weights='weight')` và đối chiếu công thức độc lập; xuất unweighted Q riêng. Báo density/isolate theo toàn bộ và cohort hợp lệ, coverage toàn bộ (1.866 Bad) và hợp lệ (1.726 Bad); enrichment theo cả hai tỷ lệ nền, với ratio hợp lệ tính trên thành viên hợp lệ của cộng đồng. ARI trên active chung; báo kích thước giao và Jaccard; ARI trên toàn bộ/cohort hợp lệ với mỗi isolate là singleton. Không xem Q cao hoặc Bad enrichment cao là bằng chứng xác nhận campaign; không dùng nhãn để lựa chọn cấu hình tối ưu. Báo cohort analysis là transductive mô tả, không phải performance detection held-out.

## 4. Kết quả đã chạy trên dữ liệu thật từ PA2.rar
Đã so SHA256 metadata/labels/384d/checkpoint với Phase 1; trích lại 128d có max abs diff 4.2915344e-6 so với bản lưu trong RAR. B2 và S01–S04 đã chạy search và kiểm tra cấu trúc bằng CPU. Tất cả 4 kiểm tra quan hệ tập cạnh subset theo k/threshold PASS; không cạnh thiếu tweet/mixed. Xem `verified_structure/`. Các số này chưa bao gồm Leiden/ARI/Q mới. Không đưa các cộng đồng và modularity của graph fusion cũ vào kết quả PA2 mới.

## 5. Chạy trên Windows/Jupyter
Giải nén ZIP vào `C:\Users\Laptop\Projects\SNA-GROUP3-FINAL\final\e3_outputs\evaluation_sensitivity\PA2_fixed` (các file .py/.ipynb phải nằm trực tiếp trong thư mục này). Không cần copy dataset từ RAR nếu repo final có file thật đã qua Git LFS và SHA khớp.

Tại PowerShell từ repo root:

```powershell
python -m pip install -r .\final\e3_outputs\evaluation_sensitivity\PA2_fixed\requirements.txt
python -m notebook
```
Mở `E3_PA2_Phase4_FIXED.ipynb` và chạy các cell; hoặc chạy CLI:

```powershell
python .\final\e3_outputs\evaluation_sensitivity\PA2_fixed\pa2_similarity.py --base .\final --out .\final\e3_outputs\evaluation_sensitivity\PA2_fixed\experiments\run01 --device cpu
```
Chọn thư mục output mới cho từng lần chạy. `--raw-baseline` thêm R0, `--run-b1` chạy B1, `--retrained <path>` thêm B3 nếu có checkpoint E1 retrained đã xác minh nguồn. Không cần GPU, batch mặc định 256; giảm batch nếu thiếu RAM. Tất cả artifacts cũ được giữ nguyên. 

## 6. Kiểm thử / blocker
Core synthetic tests PASS (filter, graph metrics, Q formula, ARI và community profiles). Chưa chạy Leiden smoke test hoặc full community detection trong môi trường tạo gói vì thiếu igraph/leidenalg và không cài được. Notebook thực thi smoke test trước khi chạy thật. B1 chưa tái chạy; B3 thiếu checkpoint, không tạo số liệu giả. Người 2 chạy notebook và kiểm tra `validation_report.json`, bàn giao metrics, assignments, ARI, community profiles và figures. Người 1 review phương pháp/Leiden. Người 3 cập nhật report sau khi có kết quả mới đầy đủ. Không merge vào final trước khi review.
