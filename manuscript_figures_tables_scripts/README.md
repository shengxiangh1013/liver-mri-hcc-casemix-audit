# Final Figure & Table Generation Scripts

本文件夹汇总了论文最终投稿版（v2.4/v2.5）全部主图、补充图、主表、图注及电子补充材料的本地 Python 生成脚本（均直接从磁盘核验 CSV 动态读取，无硬编码）。

## 依赖环境
- Python 3.x（`numpy`, `pandas`, `matplotlib`, `Pillow`, `python-docx`）

## 脚本清单与建议运行顺序

1. **`generate_main_figures_v2_2.py`**
   - 用途：生成 4 张主图（`Figure 1`–`Figure 4`，精确 180 mm 双栏印刷宽度）
   - 产出：`figures_png/`（300 DPI PNG）、`figures_tiff/`（600 DPI LZW TIFF）、`figures_pdf/`（PDF）、`figures_svg/`（SVG）

2. **`generate_supp_figures_v2_1.py`**
   - 用途：生成 3 张补充图（`Figure S1`–`Figure S3`，精确 180 mm 印刷宽度）
   - 产出：`figures_png/`（300 DPI PNG）、`figures_tiff/`（600 DPI LZW TIFF）

3. **`build_main_tables_v2_5.py`**
   - 用途：生成 4 张主表 Word（三线表、纯黑白排版、自动断言校验）
   - 产出：`Main_Tables_1_to_4_v2.5.docx`

4. **`build_esm_v2_4.py`**
   - 用途：生成完整电子补充材料 Word（`Methods S1–S7`、`Tables S1–S12` 及内嵌 `Figures S1–S3`；运行前需先生成补充图）
   - 产出：`Electronic_Supplementary_Material_v2.4.docx`

5. **`build_figure_legends_v2_5.py`**
   - 用途：生成全部主图与补充图的中英双语图题与图注 Word
   - 产出：`Figure_Legends_v2.5.docx`
