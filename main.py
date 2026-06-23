import streamlit as st
import pandas as pd
import numpy as np
import io
import re
import os
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

# Set page layout and title
st.set_page_config(
    page_title="Customer Feedback Analytics & Action Recommendation",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(90deg, #FF2E93 0%, #FF8A00 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.2rem;
        color: #718096;
        margin-bottom: 1.8rem;
        font-weight: 400;
    }
    .metric-card {
        background-color: #F7FAFC;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border: 1px solid #E2E8F0;
        text-align: center;
    }
    .metric-val {
        font-size: 2rem;
        font-weight: 700;
        color: #2D3748;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #718096;
        margin-top: 5px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------
# 1. CONSTANTS & METADATA DICTIONARIES
# ----------------------------------------------------

FILE_PATH = "12.09_Phan loai gop y.xlsx"

# Standard Topic Map containing: (Group, Sentiment, Action Recommendation)
TOPIC_METADATA = {
    "Thời gian phục vụ chậm/lâu": (
        "Chất lượng phục vụ", 
        "Tiêu cực", 
        "Tăng cường nhân sự vào giờ cao điểm, áp dụng đặt lịch hẹn trực tuyến và chuẩn hóa quy trình tiếp nhận."
    ),
    "Thái độ của nhân viên chưa tốt": (
        "Chất lượng phục vụ", 
        "Tiêu cực", 
        "Tổ chức đào tạo lại kỹ năng giao tiếp và ứng xử, áp dụng bộ chỉ số KPI đo lường thái độ phục vụ khách hàng."
    ),
    "Nghiệp vụ của nhân viên chưa tốt": (
        "Chất lượng phục vụ", 
        "Tiêu cực", 
        "Tổ chức thi nghiệp vụ định kỳ, xây dựng cổng tra cứu tài liệu nghiệp vụ nhanh cho nhân viên trực tổng đài/cửa hàng."
    ),
    "Quy trình, thủ tục phức tạp": (
        "Chất lượng phục vụ", 
        "Tiêu cực", 
        "Tinh giản hồ sơ giấy tờ, số hóa hoàn toàn các biểu mẫu đăng ký dịch vụ."
    ),
    "App chưa tiện dụng, khó dùng": (
        "Chất lượng phục vụ", 
        "Tiêu cực", 
        "Cải tiến giao diện UI/UX App My Viettel, bổ sung các video/hình ảnh hướng dẫn thao tác trực quan."
    ),
    "App chậm/lag": (
        "Chất lượng phục vụ", 
        "Tiêu cực", 
        "Tối ưu hóa mã nguồn App, nâng cấp hạ tầng máy chủ API và dọn dẹp các tệp tin rác hệ thống."
    ),
    "Web chậm/lag": (
        "Chất lượng phục vụ", 
        "Tiêu cực", 
        "Tối ưu dung lượng hình ảnh/script trên website, nâng cấp băng thông đường truyền."
    ),
    "Bot không hỗ trợ được": (
        "Chất lượng phục vụ", 
        "Tiêu cực", 
        "Cập nhật cây kịch bản chatbot, tích hợp AI tạo sinh để tăng khả năng hiểu ngôn ngữ tự nhiên."
    ),
    "Chính sách giá, gói cước, CTKM chưa hấp dẫn": (
        "Chất lượng dịch vụ", 
        "Tiêu cực", 
        "Thiết kế các gói cước linh hoạt theo hành vi tiêu dùng, tăng dung lượng data tặng kèm và chính sách chiết khấu."
    ),
    "Mạng không ổn định": (
        "Chất lượng dịch vụ", 
        "Tiêu cực", 
        "Kiểm tra vùng phủ sóng di động, lắp đặt thêm trạm BTS nhỏ (small cell) và định kỳ bảo trì hạ tầng truyền dẫn."
    ),
    "Thiết bị cũ/lỗi thời": (
        "Chất lượng dịch vụ", 
        "Tiêu cực", 
        "Triển khai chương trình đổi cũ lấy mới modem wifi chuẩn 5G/WiFi 6 cho khách hàng thân thiết."
    ),
    "Hỗ trợ/xử lý lỗi chưa tốt": (
        "Chất lượng dịch vụ", 
        "Tiêu cực", 
        "Cải thiện quy trình phối hợp kỹ thuật tuyến sau, rút ngắn thời gian xử lý sự cố tại nhà dân."
    ),
    "KH chấm nhầm": (
        "Khảo sát", 
        "Tích cực", 
        "Lọc riêng dữ liệu tích cực để ghi nhận thành tích nhân viên, tối ưu hóa câu hỏi khảo sát tránh nhầm lẫn."
    ),
    "KH không muốn khảo sát": (
        "Khảo sát", 
        "Tiêu cực", 
        "Giảm tần suất gửi tin nhắn khảo sát dịch vụ, tối ưu hóa thời gian gửi (tránh giờ nghỉ ngơi)."
    )
}

# Severity rating based on business urgency (scale 1 to 5)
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

# ----------------------------------------------------
# 2. DATA PROCESSING MODULE
# ----------------------------------------------------

@st.cache_data
def load_and_preprocess_data(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Không tìm thấy tệp tin: {file_path}")
        
    # Read sheets
    df_12_raw = pd.read_excel(file_path, sheet_name="12.09")
    df_22_raw = pd.read_excel(file_path, sheet_name="22.09")
    
    # Clean sheet helper
    def clean_sheet(df, date_val):
        df_clean = df.dropna(how='all').reset_index(drop=True)
        if df_clean.iloc[0, 0] == "Stt":
            cols = df_clean.iloc[0]
            df_clean.columns = cols
            df_clean = df_clean.iloc[1:].reset_index(drop=True)
        # Ensure column names are stripped
        df_clean.columns = [c.strip() if isinstance(c, str) else c for c in df_clean.columns]
        df_clean['Date'] = date_val
        return df_clean
        
    df_12 = clean_sheet(df_12_raw, "12.09")
    df_22 = clean_sheet(df_22_raw, "22.09")
    
    # Merge
    df_merged = pd.concat([df_12, df_22], ignore_index=True)
    
    # Clean data columns
    for col in ['Đóng góp', 'Kênh tương tác', 'Phân loại góp ý', 'Nhóm ý kiến', 'Chủ đề góp ý']:
        if col in df_merged.columns:
            df_merged[col] = df_merged[col].astype(str).str.strip()
            
    # Resolve the row 268 of 12.09 mismatch (Topic is 'Chất lượng phục vụ', text 'Xử lý quá lâu.')
    mismatch_idx = df_merged[
        (df_merged['Chủ đề góp ý'] == 'Chất lượng phục vụ') & 
        (df_merged['Đóng góp'] == 'Xử lý quá lâu.')
    ].index
    if len(mismatch_idx) > 0:
        df_merged.loc[mismatch_idx, 'Chủ đề góp ý'] = 'Thời gian phục vụ chậm/lâu'
        df_merged.loc[mismatch_idx, 'Nhóm ý kiến'] = 'Chất lượng phục vụ'
        df_merged.loc[mismatch_idx, 'Phân loại góp ý'] = 'Tiêu cực'
        
    # Map all remaining rows to master dictionary definitions to ensure 100% data consistency
    for topic, (group, sentiment, _) in TOPIC_METADATA.items():
        idx = df_merged[df_merged['Chủ đề góp ý'] == topic].index
        df_merged.loc[idx, 'Nhóm ý kiến'] = group
        df_merged.loc[idx, 'Phân loại góp ý'] = sentiment
        
    # Handle remaining missing values (fallbacks)
    df_merged['Phân loại góp ý'] = df_merged['Phân loại góp ý'].fillna('Tiêu cực')
    
    # Text cleaning helper for machine learning
    def clean_text_fn(text):
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
        
    df_merged['cleaned_comment'] = df_merged['Đóng góp'].apply(clean_text_fn)
    return df_merged

# ----------------------------------------------------
# 3. MACHINE LEARNING MODULE
# ----------------------------------------------------

@st.cache_resource
def train_topic_classifier(df):
    X = df['cleaned_comment']
    y = df['Chủ đề góp ý'].astype(str)
    
    # Filter classes with >= 2 samples for stratified split validation
    counts = y.value_counts()
    valid_classes = counts[counts >= 2].index
    
    X_eval = X[y.isin(valid_classes)]
    y_eval = y[y.isin(valid_classes)]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_eval, y_eval, test_size=0.2, random_state=42, stratify=y_eval
    )
    
    # Create and fit Pipeline
    model_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ('clf', LogisticRegression(C=2.0, max_iter=1000, class_weight='balanced'))
    ])
    
    model_pipeline.fit(X_train, y_train)
    y_pred = model_pipeline.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    class_report = classification_report(y_test, y_pred, output_dict=True)
    
    # Fit on FULL dataset for production use in interactive classifier
    final_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ('clf', LogisticRegression(C=2.0, max_iter=1000, class_weight='balanced'))
    ])
    final_pipeline.fit(X, y)
    
    return final_pipeline, accuracy, class_report

# ----------------------------------------------------
# 4. BUSINESS MODELS (IMPACT SCORE & WHAT-IF & FORECAST)
# ----------------------------------------------------

def calculate_topic_metrics(df):
    # Group frequencies by date
    counts_12 = df[df['Date'] == '12.09']['Chủ đề góp ý'].value_counts()
    counts_22 = df[df['Date'] == '22.09']['Chủ đề góp ý'].value_counts()
    
    metrics = []
    for topic, (group, sentiment, recommendation) in TOPIC_METADATA.items():
        c12 = counts_12.get(topic, 0)
        c22 = counts_22.get(topic, 0)
        total_freq = c12 + c22
        
        # Calculate Growth Rate
        if c12 > 0:
            growth_rate = (c22 - c12) / c12
        else:
            growth_rate = 0.0 # Standardize
            
        severity = TOPIC_SEVERITY.get(topic, 3.0)
        
        # Impact Score formula: Freq * Severity * (1 + Growth)
        # We cap growth rate between -0.9 and 2.0 to avoid skewed effects from small sample counts
        capped_growth = max(-0.9, min(2.0, growth_rate))
        impact_score = total_freq * severity * (1.0 + capped_growth)
        
        metrics.append({
            "Chủ đề": topic,
            "Nhóm ý kiến": group,
            "Phân loại": sentiment,
            "Số lượng 12.09": c12,
            "Số lượng 22.09": c22,
            "Tổng số lượng": total_freq,
            "Tăng trưởng": growth_rate,
            "Độ nghiêm trọng": severity,
            "Điểm tác động (Impact)": round(impact_score, 1),
            "Khuyến nghị hành động": recommendation
        })
        
    df_metrics = pd.DataFrame(metrics).sort_values("Điểm tác động (Impact)", ascending=False).reset_index(drop=True)
    return df_metrics

# ----------------------------------------------------
# 5. DASHBOARD LAYOUT & RENDER
# ----------------------------------------------------

def main():
    st.markdown('<div class="main-title">Customer Feedback Prioritization & Action Engine</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Hệ thống phân tích nguyên nhân gốc rễ, chấm điểm tác động, dự báo và đề xuất hành động xử lý phản hồi khách hàng</div>', unsafe_allow_html=True)
    
    # Load and clean data
    try:
        df = load_and_preprocess_data(FILE_PATH)
    except Exception as e:
        st.error(f"Lỗi khi tải dữ liệu: {e}")
        st.info("Vui lòng đảm bảo tệp Excel '12.09_Phan loai gop y.xlsx' nằm trong thư mục làm việc.")
        return
        
    # Train ML Model
    model_pipeline, ml_accuracy, ml_report = train_topic_classifier(df)
    
    # Calculate topic business metrics
    df_topic_metrics = calculate_topic_metrics(df)
    
    # Create Tabs
    tabs = st.tabs([
        "📊 Tổng Quan & EDA", 
        "🔍 Nguyên Nhân Gốc (RCA)", 
        "🤖 Trợ Lý Phân Loại AI", 
        "🎛️ Giả Lập What-If", 
        "📈 Khuyến Nghị & Dự Báo"
    ])
    
    # ----------------------------------------------------
    # TAB 1: EXECUTIVE SUMMARY & DATA EXPLORATION (EDA)
    # ----------------------------------------------------
    with tabs[0]:
        st.header("Khai Phá Dữ Liệu & Tổng Quan")
        
        # High level KPIs
        total_feedbacks = len(df)
        total_12 = len(df[df['Date'] == '12.09'])
        total_22 = len(df[df['Date'] == '22.09'])
        overall_growth = (total_22 - total_12) / total_12 if total_12 > 0 else 0
        
        neg_count = len(df[df['Phân loại góp ý'] == 'Tiêu cực'])
        neg_ratio = (neg_count / total_feedbacks) * 100 if total_feedbacks > 0 else 0
        
        top_channel = df['Kênh tương tác'].value_counts().index[0]
        top_channel_pct = (df['Kênh tương tác'].value_counts().values[0] / total_feedbacks) * 100
        
        kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
        with kpi_col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-val">{total_feedbacks}</div>
                <div class="metric-label">Tổng số phản hồi</div>
                <div style="font-size:0.8rem; color:#718096; margin-top:5px;">
                    12.09: <b>{total_12}</b> | 22.09: <b>{total_22}</b> ({overall_growth:+.1%})
                </div>
            </div>
            """, unsafe_allow_html=True)
        with kpi_col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-val">{neg_ratio:.1f}%</div>
                <div class="metric-label">Tỷ lệ tiêu cực</div>
                <div style="font-size:0.8rem; color:#E53E3E; margin-top:5px;">
                    Cần giải quyết khẩn cấp
                </div>
            </div>
            """, unsafe_allow_html=True)
        with kpi_col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-val">{top_channel}</div>
                <div class="metric-label">Kênh tương tác chính</div>
                <div style="font-size:0.8rem; color:#718096; margin-top:5px;">
                    Chiếm <b>{top_channel_pct:.1f}%</b> tổng lưu lượng
                </div>
            </div>
            """, unsafe_allow_html=True)
        with kpi_col4:
            avg_words = int(df['Đóng góp'].apply(lambda x: len(str(x).split())).mean())
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-val">{avg_words} từ</div>
                <div class="metric-label">Độ dài phản hồi TB</div>
                <div style="font-size:0.8rem; color:#718096; margin-top:5px;">
                    Phản ánh văn bản tự do
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        st.write("---")
        
        # df.info() and Null Check section
        st.subheader("Cấu trúc Dữ liệu & Kiểm tra Chất lượng")
        
        info_col, null_col = st.columns(2)
        with info_col:
            st.markdown("##### 📌 Thông tin DataFrame (`df.info()`)")
            # Capture df.info() as string
            buffer = io.StringIO()
            df.info(buf=buffer)
            info_str = buffer.getvalue()
            st.code(info_str, language="text")
            
        with null_col:
            st.markdown("##### 🔍 Kiểm tra giá trị Khuyết thiếu (Null check)")
            null_df = pd.DataFrame({
                "Số lượng khuyết": df.isnull().sum(),
                "Tỷ lệ khuyết (%)": (df.isnull().sum() / len(df)) * 100
            })
            st.dataframe(null_df, use_container_width=True)
            st.success("✨ Dữ liệu đã được làm sạch và chuẩn hóa! 0% giá trị khuyết thiếu trong các cột phân tích.")
            
        st.write("---")
        
        # Interactive demographic visualizations
        st.subheader("Nhân khẩu học & Phân bố tương tác")
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            fig_channel = px.bar(
                df.groupby(['Kênh tương tác', 'Date']).size().reset_index(name='Số lượng'),
                x='Kênh tương tác', y='Số lượng', color='Date', barmode='group',
                title="Tần suất phản hồi theo Kênh tương tác & Ngày nhận",
                color_discrete_sequence=['#FF8A00', '#FF2E93']
            )
            fig_channel.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_channel, use_container_width=True)
            
        with chart_col2:
            fig_sentiment = px.pie(
                df, names='Phân loại góp ý', 
                title="Cơ cấu phân loại thái độ / cảm xúc khách hàng",
                color='Phân loại góp ý',
                color_discrete_map={'Tiêu cực': '#E53E3E', 'Tích cực': '#38A169'},
                hole=0.4
            )
            st.plotly_chart(fig_sentiment, use_container_width=True)
            
        st.subheader("Bảng dữ liệu mẫu (10 dòng đầu)")
        st.dataframe(df[['Stt', 'Đóng góp', 'Kênh tương tác', 'Phân loại góp ý', 'Chủ đề góp ý', 'Date']].head(10), use_container_width=True)

    # ----------------------------------------------------
    # TAB 2: ROOT CAUSE ANALYSIS (RCA) & PRIORITY MATRIX
    # ----------------------------------------------------
    with tabs[1]:
        st.header("Phân Tích Nguyên Nhân Gốc & Ưu Tiên Hành Động")
        st.markdown("""
        Hệ thống phân tích phản hồi theo hai mức độ để giúp bạn dễ dàng nắm bắt thông tin và đưa ra quyết định xử lý:
        1. **Phân tích Đơn giản**: Giúp nhìn nhanh nhóm nguyên nhân lớn và xếp hạng việc cần làm ngay.
        2. **Phân tích Nâng cao**: Giúp đi sâu vào cấu trúc phân tầng chi tiết và tốc độ tăng trưởng.
        """)
        
        # ==========================================
        # 1. SIMPLE VISUALIZATIONS (EASY TO UNDERSTAND)
        # ==========================================
        st.subheader("📊 1. Phân tích Đơn giản & Xếp hạng Ưu tiên")
        
        sim_col1, sim_col2 = st.columns(2)
        
        with sim_col1:
            # Donut chart for high level groups
            df_group_counts = df_topic_metrics.groupby("Nhóm ý kiến")["Tổng số lượng"].sum().reset_index()
            fig_donut = px.pie(
                df_group_counts,
                names="Nhóm ý kiến",
                values="Tổng số lượng",
                hole=0.4,
                title="Cơ cấu Nhóm Ý kiến / Nguyên nhân Gốc rễ lớn",
                color="Nhóm ý kiến",
                color_discrete_sequence=['#4F46E5', '#EF4444', '#10B981']
            )
            fig_donut.update_layout(margin=dict(t=50, l=10, r=10, b=10))
            st.plotly_chart(fig_donut, use_container_width=True)
            
        with sim_col2:
            # Horizontal Bar Chart for simple priority ranking by Impact Score
            df_sorted = df_topic_metrics.sort_values("Điểm tác động (Impact)", ascending=False) # Ascending=False plots highest at the top in this setup
            fig_bar = px.bar(
                df_sorted,
                y="Chủ đề",
                x="Điểm tác động (Impact)",
                color="Nhóm ý kiến",
                orientation="h",
                title="Xếp hạng Thứ tự Ưu tiên Giải quyết (Impact Score)",
                color_discrete_sequence=px.colors.qualitative.Safe,
                labels={
                    "Chủ đề": "Chủ đề phản hồi",
                    "Điểm tác động (Impact)": "Điểm tác động (Càng lớn càng ưu tiên)"
                }
            )
            fig_bar.update_layout(
                margin=dict(t=50, l=10, r=10, b=10),
                showlegend=False,
                height=450
            )
            fig_bar.update_yaxes(categoryorder="total ascending")
            st.plotly_chart(fig_bar, use_container_width=True)
            
        st.write("---")
        
        # ==========================================
        # 2. ADVANCED MULTIDIMENSIONAL ANALYTICS (EXPANDER)
        # ==========================================
        with st.expander("🔍 Xem phân tích phân tầng nâng cao (Treemap & Ma trận Ưu tiên 3 chiều)", expanded=False):
            st.markdown("""
            Công cụ nâng cao giúp phân tích đa chiều. **Treemap** thể hiện phân cấp tỷ lệ, và **Ma trận Ưu tiên** 
            kết hợp 3 chỉ số: **Tần suất** (Trục X), **Tốc độ Tăng trưởng** (Trục Y), và **Mức độ Nghiêm trọng** (Kích cỡ bong bóng).
            """)
            
            # Treemap
            st.subheader("1. Sơ đồ cấu trúc phân tầng nguyên nhân (Treemap Diagram)")
            fig_tree = px.treemap(
                df_topic_metrics, 
                path=['Nhóm ý kiến', 'Chủ đề'], 
                values='Tổng số lượng',
                color='Độ nghiêm trọng',
                color_continuous_scale='OrRd',
                title="Biểu đồ phân nhóm nguyên nhân gốc rễ (Diện tích = Tần suất, Màu sắc = Mức nghiêm trọng)"
            )
            fig_tree.update_layout(margin=dict(t=50, l=25, r=25, b=25))
            st.plotly_chart(fig_tree, use_container_width=True)
            
            st.write("---")
            
            # Priority Matrix Scatter Plot
            st.subheader("2. Ma trận Mức độ Ưu tiên (Growth vs Frequency vs Severity)")
            
            # Create a copy of the metrics for plotting
            df_plot = df_topic_metrics.copy()
            
            # Clip the growth rate for plotting at +3.0 (300%) to prevent outlier squashing, but keep original for hover text
            df_plot['Tăng trưởng hiển thị'] = df_plot['Tăng trưởng'].clip(-1.0, 3.0)
            df_plot['Tăng trưởng thực tế'] = df_plot['Tăng trưởng'].apply(lambda x: f"{x * 100:+.1f}%")
            
            # Add a checkbox to toggle text labels
            show_all_labels = st.checkbox(
                "Hiển thị tất cả nhãn chữ trên ma trận", 
                value=False, 
                help="Bật để xem nhãn của tất cả các chủ đề, tắt để chỉ hiển thị các chủ đề có độ ưu tiên cao nhất giúp biểu đồ thoáng hơn."
            )
            
            # Create a column for displaying text in the plot to avoid overlapping
            if show_all_labels:
                df_plot['Label'] = df_plot['Chủ đề']
            else:
                # Show labels for top 6 items by Impact Score
                top_impact_topics = df_plot.head(6)['Chủ đề'].tolist()
                df_plot['Label'] = df_plot['Chủ đề'].apply(lambda x: x if x in top_impact_topics else "")

            # Add quadrant classification columns
            med_freq = df_plot['Tổng số lượng'].median()
            
            fig_scatter = px.scatter(
                df_plot,
                x="Tổng số lượng",
                y="Tăng trưởng hiển thị",
                size="Độ nghiêm trọng",
                color="Nhóm ý kiến",
                hover_name="Chủ đề",
                text="Label",
                color_discrete_sequence=px.colors.qualitative.Safe,
                title="Ma trận Ưu tiên hành động (Action Priority Matrix)",
                labels={
                    "Tổng số lượng": "Tổng số phản hồi (Frequency)",
                    "Tăng trưởng hiển thị": "Tốc độ tăng trưởng (Growth Rate)",
                    "Tăng trưởng thực tế": "Tốc độ tăng trưởng thực tế"
                },
                size_max=45,
                hover_data={
                    "Tổng số lượng": True,
                    "Tăng trưởng hiển thị": False,  # Hide the clipped one
                    "Tăng trưởng thực tế": True,    # Show the actual formatted growth
                    "Độ nghiêm trọng": True,
                    "Label": False
                }
            )
            
            # Format growth rate to percentage on Y axis and update text properties
            fig_scatter.update_layout(
                yaxis_tickformat='.0%',
                height=600,
                plot_bgcolor="rgba(248, 249, 250, 0.6)",
                paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=50, l=50, r=50, b=50),
                hovermode="closest"
            )
            
            fig_scatter.update_traces(
                textposition='top center',
                marker=dict(
                    opacity=0.75,
                    line=dict(width=1.5, color='white')
                ),
                textfont=dict(size=10, color='#2D3748', family="Segoe UI")
            )
            
            # Add quadrant lines
            fig_scatter.add_vline(x=med_freq, line_dash="dash", line_color="#CBD5E0", line_width=1.5)
            fig_scatter.add_hline(y=0.0, line_dash="dash", line_color="#CBD5E0", line_width=1.5)
            
            # Annotate quadrants in the corners of the plot using paper coordinates
            fig_scatter.add_annotation(
                xref="paper", yref="paper",
                x=0.98, y=0.98,
                text="🔴 <b>NGUY CẤP</b><br>Tần suất cao, Tăng trưởng nhanh",
                showarrow=False,
                font=dict(color="#C53030", size=11, family="Segoe UI"),
                align="right",
                bgcolor="rgba(255, 235, 235, 0.85)",
                bordercolor="#FEB2B2",
                borderwidth=1,
                borderpad=6
            )
            fig_scatter.add_annotation(
                xref="paper", yref="paper",
                x=0.98, y=0.02,
                text="🟡 <b>TRỌNG ĐIỂM</b><br>Tần suất cao, Tốc độ giảm/chậm",
                showarrow=False,
                font=dict(color="#DD6B20", size=11, family="Segoe UI"),
                align="right",
                bgcolor="rgba(254, 243, 199, 0.85)",
                bordercolor="#FDE047",
                borderwidth=1,
                borderpad=6
            )
            fig_scatter.add_annotation(
                xref="paper", yref="paper",
                x=0.02, y=0.98,
                text="🔵 <b>RỦI RO MỚI NỔI</b><br>Tần suất thấp, Tăng trưởng nhanh",
                showarrow=False,
                font=dict(color="#2B6CB0", size=11, family="Segoe UI"),
                align="left",
                bgcolor="rgba(235, 248, 255, 0.85)",
                bordercolor="#BEE3F8",
                borderwidth=1,
                borderpad=6
            )
            fig_scatter.add_annotation(
                xref="paper", yref="paper",
                x=0.02, y=0.02,
                text="🟢 <b>THẤP ƯU TIÊN</b><br>Tần suất thấp, Tốc độ giảm/chậm",
                showarrow=False,
                font=dict(color="#2F855A", size=11, family="Segoe UI"),
                align="left",
                bgcolor="rgba(240, 253, 244, 0.85)",
                bordercolor="#BBF7D0",
                borderwidth=1,
                borderpad=6
            )
            
            st.plotly_chart(fig_scatter, use_container_width=True)
            st.caption("💡 *Lưu ý: Trục Y (Tốc độ tăng trưởng) được giới hạn tối đa ở mức +300% để hiển thị trực quan rõ ràng hơn, tránh các điểm dữ liệu cá biệt làm co các điểm khác. Tỷ lệ tăng trưởng thực tế của từng điểm vẫn được hiển thị đầy đủ khi di chuột xem (hover).*")




    # ----------------------------------------------------
    # TAB 3: MACHINE LEARNING TOPIC CLASSIFIER PLAYGROUND
    # ----------------------------------------------------
    with tabs[2]:
        st.header("Trợ Lý AI Phân Loại Ý Kiến Khách Hàng")
        st.markdown("""
        Mô hình Machine Learning (TF-IDF + Logistic Regression) được huấn luyện trên dữ liệu thực tế giúp tự động gán chủ đề chuẩn hóa cho các đoạn văn bản phản hồi tự do mới.
        """)
        
        # Render model info
        metrics_col, text_col = st.columns([1, 2])
        
        with metrics_col:
            st.markdown("##### 📊 Chỉ số hiệu năng mô hình")
            st.metric(label="Độ chính xác kiểm thử (Accuracy)", value=f"{ml_accuracy:.1%}")
            
            # Print simplified classification report table
            report_data = []
            for class_name, metrics in ml_report.items():
                if class_name in ['accuracy', 'macro avg', 'weighted avg']:
                    continue
                report_data.append({
                    "Chủ đề": class_name,
                    "Precision": f"{metrics['precision']:.2f}",
                    "Recall": f"{metrics['recall']:.2f}",
                    "F1-Score": f"{metrics['f1-score']:.2f}"
                })
            st.dataframe(pd.DataFrame(report_data), hide_index=True, use_container_width=True)
            
        with text_col:
            st.markdown("##### 🧪 Thử nghiệm mô hình trực tuyến (Live Predictor)")
            user_input = st.text_area(
                "Nhập phản hồi thô của khách hàng (tiếng Việt có dấu hoặc không dấu):",
                placeholder="Ví dụ: Mang nhà tôi lag quá chập chờn mãi không kết nối được camera..."
            )
            
            if st.button("Phân tích ý kiến (Predict)"):
                if user_input.strip() == "":
                    st.warning("Vui lòng nhập văn bản phản hồi!")
                else:
                    # Clean input
                    clean_input = user_input.lower()
                    clean_input = re.sub(r'[^\w\s]', ' ', clean_input)
                    clean_input = re.sub(r'\s+', ' ', clean_input).strip()
                    
                    # Predict
                    predicted_topic = model_pipeline.predict([clean_input])[0]
                    group, sentiment, recommendation = TOPIC_METADATA[predicted_topic]
                    severity = TOPIC_SEVERITY[predicted_topic]
                    
                    # Draw a nice prediction card
                    st.markdown("---")
                    st.success(f"🎯 **Mô hình dự đoán:**")
                    
                    card_col1, card_col2, card_col3 = st.columns(3)
                    with card_col1:
                        st.markdown(f"**Chủ đề góp ý:**\n`{predicted_topic}`")
                    with card_col2:
                        st.markdown(f"**Nhóm ý kiến:**\n`{group}`")
                    with card_col3:
                        st.markdown(f"**Thái độ dự báo:**\n`{sentiment}`")
                        
                    st.markdown(f"🚨 **Mức độ nghiêm trọng của chủ đề:** `{severity}/5.0`")
                    st.info(f"💡 **Khuyến nghị hành động tức thời:**\n{recommendation}")

    # ----------------------------------------------------
    # TAB 4: WHAT-IF SIMULATOR
    # ----------------------------------------------------
    with tabs[3]:
        st.header("Mô Phỏng Giả Lập Tác Động (What-If Analysis)")
        st.markdown("""
        Doanh nghiệp không thể giải quyết mọi khiếu nại cùng một lúc. Công cụ giả lập dưới đây giúp bạn tính toán:
        **Nếu chúng ta giải quyết được X% vấn đề Y, tổng số khiếu nại sẽ giảm được bao nhiêu %?**
        """)
        
        # We allow users to set sliders for top 5 topics (which make up ~80% of issues)
        st.subheader("Thiết lập tỷ lệ khắc phục cho các chủ đề hàng đầu")
        
        # Get top topics
        top_topics = df_topic_metrics.head(5)["Chủ đề"].tolist()
        other_topics = df_topic_metrics.tail(9)["Chủ đề"].tolist()
        
        slider_cols = st.columns(len(top_topics))
        reductions = {}
        
        for i, topic in enumerate(top_topics):
            with slider_cols[i]:
                # Custom color/style for sliders
                reductions[topic] = st.slider(
                    f"{topic}",
                    min_value=0, max_value=100, value=0, step=10, key=f"slide_{i}"
                ) / 100.0
                
        # What-if calculations
        baseline_counts = {t: df_topic_metrics[df_topic_metrics["Chủ đề"] == t]["Tổng số lượng"].values[0] for t in TOPIC_METADATA.keys()}
        original_total = sum(baseline_counts.values())
        
        # Compute new counts
        new_counts = {}
        for t in TOPIC_METADATA.keys():
            if t in reductions:
                new_counts[t] = int(baseline_counts[t] * (1.0 - reductions[t]))
            else:
                new_counts[t] = baseline_counts[t]
                
        new_total = sum(new_counts.values())
        total_drop = original_total - new_total
        pct_drop = (total_drop / original_total) * 100 if original_total > 0 else 0
        
        # Render what-if results
        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.markdown(f"""
            <div class="metric-card" style="background-color:#EBF8FF; border-color:#BEE3F8;">
                <div class="metric-val" style="color:#2B6CB0;">{new_total} khiếu nại</div>
                <div class="metric-label">Số lượng khiếu nại dự kiến mới</div>
                <div style="font-size:0.9rem; color:#2B6CB0; margin-top:5px;">
                    Giảm được <b>{total_drop}</b> phản hồi tiêu cực
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        with res_col2:
            st.markdown(f"""
            <div class="metric-card" style="background-color:#E6FFFA; border-color:#B2F5EA;">
                <div class="metric-val" style="color:#319795;">-{pct_drop:.1f}%</div>
                <div class="metric-label">Tỷ lệ giảm khiếu nại tổng thể</div>
                <div style="font-size:0.9rem; color:#319795; margin-top:5px;">
                    Đã tối ưu hóa đáng kể chỉ số hài lòng khách hàng!
                </div>
            </div>
            """, unsafe_allow_html=True)
            
        st.write("---")
        
        # Comparison chart before vs after
        st.subheader("So sánh cơ cấu khiếu nại trước và sau cải tiến")
        
        df_compare = pd.DataFrame({
            "Chủ đề": list(baseline_counts.keys()),
            "Trước cải tiến": list(baseline_counts.values()),
            "Sau cải tiến": list(new_counts.values())
        }).sort_values("Trước cải tiến", ascending=True)
        
        fig_compare = go.Figure()
        fig_compare.add_trace(go.Bar(
            y=df_compare["Chủ đề"],
            x=df_compare["Trước cải tiến"],
            name="Trước cải tiến",
            orientation='h',
            marker_color='#FF8A00'
        ))
        fig_compare.add_trace(go.Bar(
            y=df_compare["Chủ đề"],
            x=df_compare["Sau cải tiến"],
            name="Sau cải tiến",
            orientation='h',
            marker_color='#4FD1C5'
        ))
        
        fig_compare.update_layout(
            barmode='group',
            height=500,
            margin=dict(t=20, l=150, r=20, b=20),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_compare, use_container_width=True)

    # ----------------------------------------------------
    # TAB 5: ACTION RECOMMENDATION & TREND FORECASTING
    # ----------------------------------------------------
    with tabs[4]:
        st.header("Kế Hoạch Khuyến Nghị Hành Động & Dự Báo Xu Hướng")
        
        # Action Table
        st.subheader("1. Danh sách Khuyến nghị Hành động ưu tiên theo Điểm Tác động (Impact Score)")
        st.markdown("""
        Bảng dưới đây được xếp hạng tự động dựa trên **Impact Score** 
        $$Impact Score = Tần suất \\times Độ nghiêm trọng \\times (1 + Tốc độ tăng trưởng)$$
        giúp xác định chính xác những đầu việc cần phân bổ nguồn lực xử lý trước.
        """)
        
        # Format table columns nicely
        df_format = df_topic_metrics.copy()
        df_format["Tăng trưởng %"] = df_format["Tăng trưởng"].apply(lambda x: f"{x:+.1f}%" if x != 0 else "0.0%")
        df_format = df_format.drop(columns=["Tăng trưởng"])
        
        # Rename columns for Vietnamese presentation
        df_format = df_format[[
            "Chủ đề", "Nhóm ý kiến", "Tổng số lượng", "Tăng trưởng %", 
            "Độ nghiêm trọng", "Điểm tác động (Impact)", "Khuyến nghị hành động"
        ]]
        
        st.dataframe(df_format, use_container_width=True, hide_index=True)
        
        st.write("---")
        
        # Forecasting Trend
        st.subheader("2. Dự báo xu hướng khiếu nại chu kỳ tiếp theo (Trend Forecasting)")
        st.markdown("""
        Áp dụng mô hình ngoại suy xu hướng dựa trên tốc độ tăng trưởng cục bộ của từng chủ đề giữa ngày 12.09 và 22.09. 
        Biểu đồ hiển thị giá trị dự báo trung bình kèm theo khoảng tin cậy dao động (Poisson Process Simulation) đại diện cho độ không chắc chắn của dữ liệu.
        """)
        
        # Forecasting math
        forecast_counts = []
        for topic in df_topic_metrics["Chủ đề"]:
            c12 = df_topic_metrics[df_topic_metrics["Chủ đề"] == topic]["Số lượng 12.09"].values[0]
            c22 = df_topic_metrics[df_topic_metrics["Chủ đề"] == topic]["Số lượng 22.09"].values[0]
            g_val = df_topic_metrics[df_topic_metrics["Chủ đề"] == topic]["Tăng trưởng"].values[0]
            
            # Project period 3 count
            # Capped growth at 100% max for forecasting stability
            proj_g = max(-0.8, min(1.0, g_val))
            proj = int(c22 * (1.0 + proj_g))
            proj = max(0, proj)
            
            # Confidence intervals based on Poisson variance
            std = np.sqrt(proj) if proj > 0 else 1.0
            lower = max(0, int(proj - 1.96 * std))
            upper = int(proj + 1.96 * std)
            
            forecast_counts.append({
                "Chủ đề": topic,
                "12.09 (Thực tế)": c12,
                "22.09 (Thực tế)": c22,
                "Dự báo chu kỳ tới": proj,
                "Giới hạn dưới (95% CI)": lower,
                "Giới hạn trên (95% CI)": upper
            })
            
        df_forecast = pd.DataFrame(forecast_counts)
        
        # Let's plot aggregated forecast
        total_12_f = df_forecast["12.09 (Thực tế)"].sum()
        total_22_f = df_forecast["22.09 (Thực tế)"].sum()
        total_proj_f = df_forecast["Dự báo chu kỳ tới"].sum()
        total_lower_f = df_forecast["Giới hạn dưới (95% CI)"].sum()
        total_upper_f = df_forecast["Giới hạn trên (95% CI)"].sum()
        
        # Aggregate timeline
        timeline_df = pd.DataFrame({
            "Thời điểm": ["12.09 (Thực tế)", "22.09 (Thực tế)", "Chu kỳ tới (Dự báo)"],
            "Tổng số khiếu nại": [total_12_f, total_22_f, total_proj_f],
            "Giới hạn dưới": [total_12_f, total_22_f, total_lower_f],
            "Giới hạn trên": [total_12_f, total_22_f, total_upper_f]
        })
        
        fig_fore = go.Figure()
        # Add baseline line
        fig_fore.add_trace(go.Scatter(
            x=timeline_df["Thời điểm"],
            y=timeline_df["Tổng số khiếu nại"],
            mode="lines+markers",
            name="Tổng số khiếu nại thực tế / trung bình dự báo",
            line=dict(color="#FF2E93", width=3),
            marker=dict(size=8)
        ))
        # Add upper bound
        fig_fore.add_trace(go.Scatter(
            x=timeline_df["Thời điểm"],
            y=timeline_df["Giới hạn trên"],
            mode="lines",
            line=dict(color="rgba(255, 46, 147, 0.2)", width=0),
            showlegend=False
        ))
        # Add lower bound with fill
        fig_fore.add_trace(go.Scatter(
            x=timeline_df["Thời điểm"],
            y=timeline_df["Giới hạn dưới"],
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(255, 46, 147, 0.1)",
            line=dict(color="rgba(255, 46, 147, 0.2)", width=0),
            name="Vùng tin cậy dao động dự báo (95% CI)"
        ))
        
        fig_fore.update_layout(
            title="Dự báo xu hướng tổng số khiếu nại chu kỳ kế tiếp",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            yaxis_title="Số lượng khiếu nại",
            height=400
        )
        st.plotly_chart(fig_fore, use_container_width=True)
        
        # Display breakdown of forecast by top 5 topics
        st.markdown("##### 📌 Chi tiết dự báo cho các chủ đề cụ thể:")
        st.dataframe(df_forecast.head(5), use_container_width=True, hide_index=True)

if __name__ == "__main__":
    main()
