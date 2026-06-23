import os
import re
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set encoding for standard output to UTF-8
sys.stdout.reconfigure(encoding='utf-8')

# Ensure output directory for plots exists
os.makedirs("eda_plots", exist_ok=True)

print("=========================================")
print("STARTING DATA PIPELINE")
print("=========================================")

# 1. Read Sheets
file_path = "12.09_Phan loai gop y.xlsx"
if not os.path.exists(file_path):
    print(f"Error: Excel file not found at {file_path}")
    sys.exit(1)

print(f"Loading data from: {file_path}")
xls = pd.ExcelFile(file_path)

# Helper function to clean raw sheet data
def clean_raw_sheet(df, date_label):
    df_clean = df.dropna(how='all').reset_index(drop=True)
    if df_clean.iloc[0, 0] == "Stt":
        cols = df_clean.iloc[0]
        df_clean.columns = cols
        df_clean = df_clean.iloc[1:].reset_index(drop=True)
    elif df_clean.iloc[1, 0] == "Stt":
        cols = df_clean.iloc[1]
        df_clean.columns = cols
        df_clean = df_clean.iloc[2:].reset_index(drop=True)
        
    df_clean.columns = [c.strip() if isinstance(c, str) else c for c in df_clean.columns]
    
    # Add feedback date label as requested
    df_clean['Ngày feedback'] = date_label
    return df_clean

df_12 = clean_raw_sheet(pd.read_excel(file_path, sheet_name="12.09"), "12.09")
df_22 = clean_raw_sheet(pd.read_excel(file_path, sheet_name="22.09"), "22.09")

print(f"Sheet 12.09 shape: {df_12.shape}")
print(f"Sheet 22.09 shape: {df_22.shape}")

# 2. Merge Dataframes (ensure full column names are preserved)
df_merged = pd.concat([df_12, df_22], ignore_index=True)
print(f"Merged dataframe shape: {df_merged.shape}")

# 3. Clean DataFrame
print("\n--- Data Cleaning & Standardization ---")
# Strip whitespace and handle nan values from string columns
for col in ['Đóng góp', 'Kênh tương tác', 'Phân loại góp ý', 'Nhóm ý kiến', 'Chủ đề góp ý']:
    if col in df_merged.columns:
        df_merged[col] = df_merged[col].astype(str).str.strip()
        df_merged[col] = df_merged[col].replace('nan', '')

# Resolve row 268 of 12.09 mismatch or other similar issues
mismatch_idx = df_merged[
    (df_merged['Chủ đề góp ý'] == 'Chất lượng phục vụ') & 
    (df_merged['Đóng góp'] == 'Xử lý quá lâu.')
].index
if len(mismatch_idx) > 0:
    df_merged.loc[mismatch_idx, 'Chủ đề góp ý'] = 'Thời gian phục vụ chậm/lâu'
    df_merged.loc[mismatch_idx, 'Nhóm ý kiến'] = 'Chất lượng phục vụ'
    df_merged.loc[mismatch_idx, 'Phân loại góp ý'] = 'Tiêu cực'

# Fill missing values with defaults
df_merged['Phân loại góp ý'] = df_merged['Phân loại góp ý'].replace('', 'Tiêu cực')
df_merged['Nhóm ý kiến'] = df_merged['Nhóm ý kiến'].replace('', 'Khác')
df_merged['Chủ đề góp ý'] = df_merged['Chủ đề góp ý'].replace('', 'Khác')

# Convert 'Stt' column to numeric
df_merged['Stt'] = pd.to_numeric(df_merged['Stt'], errors='coerce')


print("Data cleaning completed successfully.")

# 4. Print df.info()
print("\n" + "="*50)
print("DATAFRAME INFO (df.info())")
print("="*50)
df_merged.info()

# 5. Print df.describe()
print("\n" + "="*50)
print("DATAFRAME DESCRIBE (df.describe())")
print("="*50)
print(df_merged.describe(include='all'))

# 6. Save Cleaned Data to CSV
cleaned_csv_path = "cleaned_feedback.csv"
df_merged.to_csv(cleaned_csv_path, index=False, encoding='utf-8-sig')
print(f"\nSaved cleaned dataset to: {cleaned_csv_path}")

# 7. Exploratory Data Analysis (EDA) & Saving Plots
print("\n" + "="*50)
print("RUNNING EDA & GENERATING PLOTS (PREMIUM VISUAL DESIGN)")
print("="*50)

# Configure plot aesthetics for a premium, clean layout
try:
    plt.rcParams['font.family'] = 'Segoe UI'
except Exception:
    plt.rcParams['font.family'] = 'DejaVu Sans'

plt.rcParams['figure.facecolor'] = '#FFFFFF'
plt.rcParams['axes.facecolor'] = '#FFFFFF'
plt.rcParams['axes.edgecolor'] = '#E2E8F0'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.color'] = '#F1F5F9'
plt.rcParams['grid.linestyle'] = '-'
plt.rcParams['grid.linewidth'] = 1.0
plt.rcParams['text.color'] = '#0F172A'
plt.rcParams['axes.labelcolor'] = '#475569'
plt.rcParams['xtick.color'] = '#64748B'
plt.rcParams['ytick.color'] = '#64748B'

# Plot 1: Sentiment Distribution
plt.figure(figsize=(7, 5))
sentiment_counts = df_merged['Phân loại góp ý'].value_counts()
colors = ['#EF4444' if x == 'Tiêu cực' else '#10B981' for x in sentiment_counts.index]
bars = plt.bar(sentiment_counts.index, sentiment_counts.values, color=colors, width=0.45, edgecolor='none', zorder=3)
plt.title('Phân bố Cảm xúc Phản hồi Khách hàng\n(Customer Sentiment Distribution)', fontsize=13, fontweight='bold', pad=15)
plt.xlabel('Phân loại cảm xúc', fontsize=10, labelpad=10)
plt.ylabel('Số lượng phản hồi', fontsize=10, labelpad=10)
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)
plt.gca().spines['left'].set_color('#E2E8F0')
plt.gca().spines['bottom'].set_color('#E2E8F0')
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Add values on top of bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, height + 10, f"{height:,}", ha='center', va='bottom', fontsize=10, fontweight='bold', color='#1E293B')

plt.tight_layout()
plot1_path = os.path.join("eda_plots", "sentiment_distribution.png")
plt.savefig(plot1_path, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved: {plot1_path}")

# Plot 2: Interaction Channel by Date
plt.figure(figsize=(9, 5.5))
channel_date_counts = df_merged.groupby(['Kênh tương tác', 'Ngày feedback']).size().reset_index(name='Số lượng')
palette = {'12.09': '#818CF8', '22.09': '#F472B6'}
sns.barplot(data=channel_date_counts, x='Kênh tương tác', y='Số lượng', hue='Ngày feedback', palette=palette, zorder=3)
plt.title('Tần suất Phản hồi theo Kênh tương tác & Đợt nhận tin', fontsize=13, fontweight='bold', pad=15)
plt.xlabel('Kênh tương tác', fontsize=10, labelpad=10)
plt.ylabel('Số lượng phản hồi', fontsize=10, labelpad=10)
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)
plt.gca().spines['left'].set_color('#E2E8F0')
plt.gca().spines['bottom'].set_color('#E2E8F0')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(title='Đợt nhận tin', frameon=True, facecolor='#FFFFFF', edgecolor='#E2E8F0')
plt.xticks(rotation=10)
plt.tight_layout()
plot2_path = os.path.join("eda_plots", "channel_by_date.png")
plt.savefig(plot2_path, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved: {plot2_path}")

# Plot 3: Top Topics Frequency
plt.figure(figsize=(10, 6))
topic_counts = df_merged['Chủ đề góp ý'].value_counts().head(10)
colors = sns.color_palette("light:#4F46E5_r", n_colors=12)[:10]
bars = plt.barh(topic_counts.index[::-1], topic_counts.values[::-1], color=colors[::-1], height=0.6, zorder=3)
plt.title('Top 10 Chủ đề Góp ý Phổ biến nhất', fontsize=13, fontweight='bold', pad=15)
plt.xlabel('Số lượng phản hồi', fontsize=10, labelpad=10)
plt.ylabel('', fontsize=10)
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)
plt.gca().spines['left'].set_color('#E2E8F0')
plt.gca().spines['bottom'].set_color('#E2E8F0')
plt.grid(axis='x', linestyle='--', alpha=0.7)

# Add values to the right of horizontal bars
for bar in bars:
    width = bar.get_width()
    plt.text(width + 5, bar.get_y() + bar.get_height()/2.0, f"{int(width):,}", ha='left', va='center', fontsize=9, fontweight='bold', color='#1E293B')

plt.tight_layout()
plot3_path = os.path.join("eda_plots", "top_topics.png")
plt.savefig(plot3_path, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved: {plot3_path}")

# Plot 4: Sentiment distribution by Date
plt.figure(figsize=(7, 5))
palette = {'Tiêu cực': '#EF4444', 'Tích cực': '#10B981'}
sns.countplot(data=df_merged, x='Ngày feedback', hue='Phân loại góp ý', palette=palette, zorder=3)
plt.title('Tỷ lệ Phân loại Góp ý theo Đợt nhận tin', fontsize=13, fontweight='bold', pad=15)
plt.xlabel('Ngày feedback (Đợt nhận)', fontsize=10, labelpad=10)
plt.ylabel('Số lượng phản hồi', fontsize=10, labelpad=10)
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)
plt.gca().spines['left'].set_color('#E2E8F0')
plt.gca().spines['bottom'].set_color('#E2E8F0')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(title='Phân loại góp ý', frameon=True, facecolor='#FFFFFF', edgecolor='#E2E8F0')
plt.tight_layout()
plot4_path = os.path.join("eda_plots", "sentiment_by_date.png")
plt.savefig(plot4_path, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved: {plot4_path}")

# Plot 5: Donut Chart for Root Cause Groups (Nhóm ý kiến)
plt.figure(figsize=(6, 6))
group_counts = df_merged['Nhóm ý kiến'].value_counts()
colors = ['#4F46E5', '#EF4444', '#10B981']  # Modern Indigo, Red, Green
wedges, texts, autotexts = plt.pie(
    group_counts.values, 
    labels=group_counts.index, 
    autopct='%1.1f%%', 
    startangle=90, 
    colors=colors[:len(group_counts)], 
    pctdistance=0.75,
    wedgeprops=dict(width=0.35, edgecolor='w', linewidth=2),
    textprops=dict(color='#1E293B', fontsize=10, fontweight='bold')
)
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontsize(10)

plt.title('Cơ cấu Nhóm Ý kiến / Nguyên nhân Gốc rễ lớn', fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
plot5_path = os.path.join("eda_plots", "root_cause_groups.png")
plt.savefig(plot5_path, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved: {plot5_path}")

# Plot 6: Simple Priority Ranking by Business Impact Score
TOPIC_SEVERITY = {
    "Mạng không ổn định": 5.0,
    "Thái độ của nhân viên chưa tốt": 5.0,
    "Nghiệp vụ của nhân viên chưa tốt": 4.5,
    "Hỗ trợ/xử lý lỗi chưa tốt": 4.5,
    "Chính sách giá, gói cước, CTKM chưa hấp dẫn": 4.0,
    "Thời gian phục vụ chậm/lâu": 4.0,
    "App chậm/lag": 3.5,
    "Thiết bị cũ/lỗi thời": 3.5,
    "Quy trình, thủ tục phức tạp": 3.5,
    "App chưa tiện dụng, khó dùng": 3.0,
    "Web chậm/lag": 3.0,
    "Bot không hỗ trợ được": 2.5,
    "KH không muốn khảo sát": 2.0,
    "KH chấm nhầm": 1.0
}

counts_12 = df_merged[df_merged['Ngày feedback'] == '12.09']['Chủ đề góp ý'].value_counts()
counts_22 = df_merged[df_merged['Ngày feedback'] == '22.09']['Chủ đề góp ý'].value_counts()

metrics = []
for topic, severity in TOPIC_SEVERITY.items():
    c12 = counts_12.get(topic, 0)
    c22 = counts_22.get(topic, 0)
    total_freq = c12 + c22
    growth_rate = (c22 - c12) / c12 if c12 > 0 else 0.0
    capped_growth = max(-0.9, min(2.0, growth_rate))
    impact_score = total_freq * severity * (1.0 + capped_growth)
    
    group_series = df_merged[df_merged['Chủ đề góp ý'] == topic]['Nhóm ý kiến']
    group = group_series.iloc[0] if len(group_series) > 0 else "Khác"
    
    metrics.append({
        "Chủ đề": topic,
        "Nhóm ý kiến": group,
        "Điểm tác động (Impact Score)": round(impact_score, 1)
    })
df_metrics = pd.DataFrame(metrics).sort_values("Điểm tác động (Impact Score)", ascending=False)

plt.figure(figsize=(11, 7.5))
group_colors = {'Chất lượng phục vụ': '#4F46E5', 'Chất lượng dịch vụ': '#EF4444', 'Khảo sát': '#10B981'}
colors = [group_colors.get(g, '#64748B') for g in df_metrics['Nhóm ý kiến']]

# Plot categories starting from index N at the bottom, so reverse the Series to put highest at the top in matplotlib
bars = plt.barh(df_metrics['Chủ đề'][::-1], df_metrics['Điểm tác động (Impact Score)'][::-1], color=colors[::-1], height=0.6, zorder=3)
plt.title('Bảng Xếp hạng Mức độ Ưu tiên Giải quyết theo Điểm Tác động', fontsize=13, fontweight='bold', pad=15)
plt.xlabel('Điểm tác động (Tần suất x Độ nghiêm trọng x Tăng trưởng)', fontsize=10, labelpad=10)
plt.ylabel('', fontsize=10)
plt.gca().spines['top'].set_visible(False)
plt.gca().spines['right'].set_visible(False)
plt.gca().spines['left'].set_color('#E2E8F0')
plt.gca().spines['bottom'].set_color('#E2E8F0')
plt.grid(axis='x', linestyle='--', alpha=0.7)

import matplotlib.patches as mpatches
legend_patches = [mpatches.Patch(color=c, label=l) for l, c in group_colors.items() if l in df_metrics['Nhóm ý kiến'].values]
plt.legend(handles=legend_patches, title='Nhóm ý kiến', frameon=True, facecolor='#FFFFFF', edgecolor='#E2E8F0', loc='lower right')

for bar in bars:
    width = bar.get_width()
    plt.text(width + 15, bar.get_y() + bar.get_height()/2.0, f"{width:,.1f}", ha='left', va='center', fontsize=9, fontweight='bold', color='#1E293B')

plt.tight_layout()
plot6_path = os.path.join("eda_plots", "priority_impact_ranking.png")
plt.savefig(plot6_path, dpi=200, bbox_inches='tight')
plt.close()
print(f"Saved: {plot6_path}")


print("\nEDA completed! All plots saved in directory 'eda_plots'.")
print("=========================================")

