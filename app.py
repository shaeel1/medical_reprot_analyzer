import streamlit as st
import os
import tempfile
import sys
import subprocess
from PIL import Image
import re
import pandas as pd
import json
from typing import Dict, List, Tuple, Optional
import plotly.graph_objects as go
import plotly.express as px
from dotenv import load_dotenv
import openai
import warnings
import io
import fitz  # PyMuPDF for PDF processing
import base64

warnings.filterwarnings('ignore')

# Load environment variables
load_dotenv()

# Set page configuration
st.set_page_config(
    page_title="Medical Report Analyzer",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #374151;
        margin-top: 1.5rem;
    }
    .normal-value {
        color: #10B981;
        font-weight: bold;
    }
    .abnormal-value {
        color: #EF4444;
        font-weight: bold;
    }
    .warning-value {
        color: #F59E0B;
        font-weight: bold;
    }
    .report-card {
        background-color: #F3F4F6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #F3F4F6;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    .warning-box {
        background-color: #FEF3C7;
        border-left: 4px solid #F59E0B;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0.375rem;
    }
    .success-box {
        background-color: #D1FAE5;
        border-left: 4px solid #10B981;
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0.375rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# TESSERACT SETUP AND PATH CONFIGURATION
# ============================================================================

def find_tesseract_path():
    """Try to find Tesseract executable in common locations"""
    possible_paths = []

    if sys.platform == "win32":
        # Windows paths
        possible_paths = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            os.path.join(os.environ.get('ProgramFiles', ''), "Tesseract-OCR", "tesseract.exe"),
            os.path.join(os.environ.get('ProgramFiles(x86)', ''), "Tesseract-OCR", "tesseract.exe"),
        ]
    elif sys.platform == "darwin":
        # macOS paths
        possible_paths = [
            "/usr/local/bin/tesseract",
            "/opt/homebrew/bin/tesseract",
            "/usr/bin/tesseract",
        ]
    else:
        # Linux paths
        possible_paths = [
            "/usr/bin/tesseract",
            "/usr/local/bin/tesseract",
            "/bin/tesseract",
        ]

    # Also check PATH
    for path in os.environ.get('PATH', '').split(os.pathsep):
        tesseract_exe = os.path.join(path, "tesseract")
        if sys.platform == "win32":
            tesseract_exe += ".exe"
        if os.path.exists(tesseract_exe):
            return tesseract_exe

    # Check possible paths
    for path in possible_paths:
        if os.path.exists(path):
            return path

    return None


def install_tesseract_instructions():
    """Display installation instructions based on OS"""
    if sys.platform == "win32":
        return """
        <div class="warning-box">
        <h4>📦 Tesseract OCR Installation for Windows</h4>
        <p><strong>Method 1: Installer (Recommended)</strong></p>
        <ol>
            <li>Download the installer: <a href="https://github.com/UB-Mannheim/tesseract/wiki" target="_blank">Tesseract for Windows</a></li>
            <li>Run the installer</li>
            <li><strong>IMPORTANT:</strong> During installation, check the box: "Add Tesseract to your system PATH"</li>
            <li>Complete installation and restart your computer</li>
        </ol>

        <p><strong>Method 2: Manual PATH Setup</strong></p>
        <ol>
            <li>Install Tesseract to: <code>C:\\Program Files\\Tesseract-OCR</code></li>
            <li>Press <kbd>Windows + X</kbd> → "System" → "Advanced system settings"</li>
            <li>Click "Environment Variables"</li>
            <li>Under "System variables", find "Path" and click "Edit"</li>
            <li>Click "New" and add: <code>C:\\Program Files\\Tesseract-OCR</code></li>
            <li>Restart your computer</li>
        </ol>
        </div>
        """
    elif sys.platform == "darwin":
        return """
        <div class="warning-box">
        <h4>📦 Tesseract OCR Installation for macOS</h4>
        <ol>
            <li>Open Terminal</li>
            <li>Install Homebrew (if not installed):
                <pre><code>/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"</code></pre>
            </li>
            <li>Install Tesseract:
                <pre><code>brew install tesseract</code></pre>
            </li>
            <li>Verify installation:
                <pre><code>tesseract --version</code></pre>
            </li>
        </ol>
        </div>
        """
    else:
        return """
        <div class="warning-box">
        <h4>📦 Tesseract OCR Installation for Linux</h4>
        <ol>
            <li>Open Terminal</li>
            <li>Update package list:
                <pre><code>sudo apt-get update</code></pre>
            </li>
            <li>Install Tesseract:
                <pre><code>sudo apt-get install tesseract-ocr</code></pre>
            </li>
            <li>Install additional language packs (optional):
                <pre><code>sudo apt-get install tesseract-ocr-eng tesseract-ocr-all</code></pre>
            </li>
        </ol>
        </div>
        """


# Initialize session state
if 'extracted_text' not in st.session_state:
    st.session_state.extracted_text = ""
if 'analyzed_results' not in st.session_state:
    st.session_state.analyzed_results = {}
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'reference_ranges' not in st.session_state:
    # Default reference ranges (can be customized)
    st.session_state.reference_ranges = {
        'rbc': {'min': 4.5, 'max': 6.0, 'unit': 'million/μL'},
        'wbc': {'min': 4.0, 'max': 11.0, 'unit': 'thousand/μL'},
        'hemoglobin': {'min': 13.5, 'max': 17.5, 'unit': 'g/dL'},
        'hematocrit': {'min': 38.8, 'max': 50.0, 'unit': '%'},
        'platelets': {'min': 150, 'max': 450, 'unit': 'thousand/μL'},
        'glucose': {'min': 70, 'max': 100, 'unit': 'mg/dL'},
        'creatinine': {'min': 0.7, 'max': 1.3, 'unit': 'mg/dL'},
        'sodium': {'min': 135, 'max': 145, 'unit': 'mEq/L'},
        'potassium': {'min': 3.5, 'max': 5.1, 'unit': 'mEq/L'},
        'chloride': {'min': 96, 'max': 106, 'unit': 'mEq/L'},
        'calcium': {'min': 8.5, 'max': 10.2, 'unit': 'mg/dL'},
        'total_protein': {'min': 6.0, 'max': 8.3, 'unit': 'g/dL'},
        'albumin': {'min': 3.5, 'max': 5.0, 'unit': 'g/dL'},
        'bilirubin_total': {'min': 0.2, 'max': 1.2, 'unit': 'mg/dL'},
        'alt': {'min': 7, 'max': 56, 'unit': 'U/L'},
        'ast': {'min': 10, 'max': 40, 'unit': 'U/L'},
        'alk_phosphatase': {'min': 44, 'max': 147, 'unit': 'U/L'},
        'tsh': {'min': 0.4, 'max': 4.0, 'unit': 'mIU/L'},
        'cholesterol_total': {'min': 125, 'max': 200, 'unit': 'mg/dL'},
        'hdl': {'min': 40, 'max': 60, 'unit': 'mg/dL'},
        'ldl': {'min': 0, 'max': 100, 'unit': 'mg/dL'},
        'triglycerides': {'min': 0, 'max': 150, 'unit': 'mg/dL'},
    }
if 'use_pymupdf' not in st.session_state:
    st.session_state.use_pymupdf = True
if 'tesseract_found' not in st.session_state:
    st.session_state.tesseract_found = False
if 'manual_ocr_path' not in st.session_state:
    st.session_state.manual_ocr_path = ""


class MedicalReportProcessor:
    """Process medical reports from PDF and PNG files"""

    def __init__(self):
        self.tesseract_path = None
        self.setup_tesseract()

    def setup_tesseract(self):
        """Setup Tesseract OCR path"""
        # Try to find Tesseract
        tesseract_path = find_tesseract_path()

        # Check if user provided manual path
        if st.session_state.manual_ocr_path and os.path.exists(st.session_state.manual_ocr_path):
            tesseract_path = st.session_state.manual_ocr_path

        if tesseract_path:
            try:
                # Try to import pytesseract
                import pytesseract
                pytesseract.pytesseract.tesseract_cmd = tesseract_path

                # Test Tesseract
                result = subprocess.run([tesseract_path, "--version"],
                                        capture_output=True,
                                        text=True,
                                        timeout=5)
                if result.returncode == 0:
                    st.session_state.tesseract_found = True
                    self.tesseract_path = tesseract_path
                    return True
            except Exception as e:
                st.error(f"Error setting up Tesseract: {str(e)}")

        st.session_state.tesseract_found = False
        return False

    def extract_text_with_pymupdf(self, pdf_path):
        """Extract text from PDF using PyMuPDF (no OCR required for text-based PDFs)"""
        try:
            doc = fitz.open(pdf_path)
            text = ""

            for page_num in range(len(doc)):
                page = doc.load_page(page_num)

                # Try to extract text directly first
                page_text = page.get_text()
                if page_text.strip():  # If text extraction works
                    text += page_text
                elif st.session_state.tesseract_found:
                    # If no text layer and OCR is available, use OCR
                    try:
                        import pytesseract
                        pix = page.get_pixmap(dpi=300)
                        img_data = pix.tobytes("ppm")
                        image = Image.open(io.BytesIO(img_data))
                        text += pytesseract.image_to_string(image)
                    except:
                        text += f"\n[Page {page_num + 1}: Could not extract text]\n"
                else:
                    text += f"\n[Page {page_num + 1}: No text layer found. OCR not available.]\n"

            doc.close()
            return text
        except Exception as e:
            st.error(f"Error processing PDF with PyMuPDF: {str(e)}")
            return ""

    def extract_text_from_image(self, image_path):
        """Extract text from PNG/JPEG using OCR"""
        if not st.session_state.tesseract_found:
            return "[OCR not available. Please install Tesseract OCR.]"

        try:
            import pytesseract
            image = Image.open(image_path)

            # Enhance image for better OCR
            image = self.enhance_image_for_ocr(image)

            # Use custom OCR configuration
            custom_config = r'--oem 3 --psm 6'
            text = pytesseract.image_to_string(image, config=custom_config)
            return text
        except ImportError:
            return "[pytesseract not installed]"
        except Exception as e:
            return f"[OCR Error: {str(e)}]"

    def enhance_image_for_ocr(self, image):
        """Enhance image for better OCR results"""
        from PIL import ImageEnhance, ImageFilter

        # Convert to grayscale
        if image.mode != 'L':
            image = image.convert('L')

        # Increase contrast
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(2.0)

        # Increase sharpness
        enhancer = ImageEnhance.Sharpness(image)
        image = enhancer.enhance(2.0)

        # Apply slight blur to reduce noise
        image = image.filter(ImageFilter.MedianFilter(size=3))

        return image

    def parse_medical_values(self, text):
        """Parse medical values from extracted text"""
        # Common medical test patterns
        patterns = {
            'rbc': r'(?:RBC|Red Blood Cells?)[\s:]*([\d\.]+)',
            'wbc': r'(?:WBC|White Blood Cells?)[\s:]*([\d\.]+)',
            'hemoglobin': r'(?:Hemoglobin|Hb|HGB)[\s:]*([\d\.]+)',
            'hematocrit': r'(?:Hematocrit|HCT)[\s:]*([\d\.]+)',
            'platelets': r'(?:Platelets?|PLT)[\s:]*([\d\.]+)',
            'glucose': r'(?:Glucose|GLU)[\s:]*([\d\.]+)',
            'creatinine': r'(?:Creatinine|CREAT)[\s:]*([\d\.]+)',
            'sodium': r'(?:Sodium|Na)[\s:]*([\d\.]+)',
            'potassium': r'(?:Potassium|K)[\s:]*([\d\.]+)',
            'chloride': r'(?:Chloride|Cl)[\s:]*([\d\.]+)',
            'calcium': r'(?:Calcium|Ca)[\s:]*([\d\.]+)',
            'total_protein': r'(?:Total Protein|TP)[\s:]*([\d\.]+)',
            'albumin': r'(?:Albumin|ALB)[\s:]*([\d\.]+)',
            'bilirubin_total': r'(?:Total Bilirubin|TBIL)[\s:]*([\d\.]+)',
            'alt': r'(?:ALT|SGPT)[\s:]*([\d\.]+)',
            'ast': r'(?:AST|SGOT)[\s:]*([\d\.]+)',
            'alk_phosphatase': r'(?:Alkaline Phosphatase|ALP)[\s:]*([\d\.]+)',
            'tsh': r'(?:TSH|Thyroid Stimulating Hormone)[\s:]*([\d\.]+)',
            'cholesterol_total': r'(?:Total Cholesterol|CHOL)[\s:]*([\d\.]+)',
            'hdl': r'(?:HDL|High Density Lipoprotein)[\s:]*([\d\.]+)',
            'ldl': r'(?:LDL|Low Density Lipoprotein)[\s:]*([\d\.]+)',
            'triglycerides': r'(?:Triglycerides|TRIG)[\s:]*([\d\.]+)',
        }

        results = {}
        for test_name, pattern in patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    value = float(match.group(1))
                    results[test_name] = value
                except:
                    continue

        return results


class MedicalAnalyzer:
    """Analyze medical values against reference ranges"""

    @staticmethod
    def analyze_values(values_dict, reference_ranges):
        """Analyze medical values and return results"""
        results = {
            'normal': [],
            'abnormal': [],
            'critical_low': [],
            'critical_high': [],
            'summary': '',
            'details': []
        }

        for test_name, value in values_dict.items():
            if test_name in reference_ranges:
                ref_range = reference_ranges[test_name]
                min_val = ref_range['min']
                max_val = ref_range['max']
                unit = ref_range['unit']

                # Calculate percentage deviation for severity
                if value < min_val:
                    deviation = ((min_val - value) / min_val) * 100
                    if deviation > 30:
                        status = 'CRITICALLY LOW'
                        results['critical_low'].append(test_name)
                    else:
                        status = 'LOW'
                        results['abnormal'].append(test_name)
                elif value > max_val:
                    deviation = ((value - max_val) / max_val) * 100
                    if deviation > 30:
                        status = 'CRITICALLY HIGH'
                        results['critical_high'].append(test_name)
                    else:
                        status = 'HIGH'
                        results['abnormal'].append(test_name)
                else:
                    status = 'NORMAL'
                    results['normal'].append(test_name)

                # Add details
                results['details'].append({
                    'test': test_name.upper().replace('_', ' '),
                    'value': value,
                    'unit': unit,
                    'reference': f"{min_val} - {max_val} {unit}",
                    'status': status
                })

        # Generate summary
        total_tests = len(values_dict)
        normal_count = len(results['normal'])
        abnormal_count = len(results['abnormal']) + len(results['critical_low']) + len(results['critical_high'])

        if abnormal_count == 0:
            results['summary'] = f"✅ All {total_tests} tests are within normal ranges."
        else:
            results['summary'] = f"⚠️ {abnormal_count} out of {total_tests} tests are abnormal."

            if results['critical_low']:
                results['summary'] += f" Critical lows: {', '.join(results['critical_low']).upper().replace('_', ' ')}."
            if results['critical_high']:
                results[
                    'summary'] += f" Critical highs: {', '.join(results['critical_high']).upper().replace('_', ' ')}."

        return results


class ReportVisualizer:
    """Create visualizations for medical report analysis"""

    @staticmethod
    def create_gauge_chart(value, min_val, max_val, title):
        """Create a gauge chart for a single value"""
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=value,
            title={'text': title},
            domain={'x': [0, 1], 'y': [0, 1]},
            gauge={
                'axis': {'range': [min_val * 0.5, max_val * 1.5]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [min_val * 0.5, min_val], 'color': "lightgray"},
                    {'range': [min_val, max_val], 'color': "lightgreen"},
                    {'range': [max_val, max_val * 1.5], 'color': "lightgray"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': value
                }
            }
        ))
        fig.update_layout(height=300)
        return fig

    @staticmethod
    def create_comparison_chart(results, reference_ranges):
        """Create comparison chart for all values"""
        tests = []
        values = []
        mins = []
        maxs = []
        statuses = []

        for detail in results['details']:
            test_name = detail['test'].lower().replace(' ', '_')
            if test_name in reference_ranges:
                tests.append(detail['test'])
                values.append(detail['value'])
                mins.append(reference_ranges[test_name]['min'])
                maxs.append(reference_ranges[test_name]['max'])
                statuses.append(detail['status'])

        df = pd.DataFrame({
            'Test': tests,
            'Value': values,
            'Min': mins,
            'Max': maxs,
            'Status': statuses
        })

        fig = go.Figure()

        # Add min and max range
        fig.add_trace(go.Scatter(
            x=df['Test'],
            y=df['Min'],
            mode='lines',
            name='Min Reference',
            line=dict(color='gray', dash='dash')
        ))

        fig.add_trace(go.Scatter(
            x=df['Test'],
            y=df['Max'],
            mode='lines',
            name='Max Reference',
            line=dict(color='gray', dash='dash'),
            fill='tonexty',
            fillcolor='rgba(211, 211, 211, 0.3)'
        ))

        # Add actual values
        colors = ['green' if s == 'NORMAL' else 'red' for s in df['Status']]
        fig.add_trace(go.Scatter(
            x=df['Test'],
            y=df['Value'],
            mode='markers+text',
            name='Actual Value',
            marker=dict(size=15, color=colors),
            text=df['Value'].round(2),
            textposition="top center"
        ))

        fig.update_layout(
            title="Test Values vs Reference Ranges",
            xaxis_title="Test",
            yaxis_title="Value",
            hovermode="x unified",
            height=500
        )

        return fig


class MedicalChatbot:
    """Chatbot for medical report questions"""

    def __init__(self):
        self.api_key = os.getenv('OPENAI_API_KEY')
        if self.api_key:
            openai.api_key = self.api_key

    def get_response(self, question, context):
        """Get response from chatbot"""
        if not self.api_key:
            return "OpenAI API key not configured. Please add it to your .env file."

        try:
            prompt = f"""You are a medical report analysis assistant. Based on the following report data and analysis, answer the user's question.

            REPORT CONTEXT:
            {context}

            USER QUESTION: {question}

            Please provide a helpful, accurate response based on the medical data. If you're unsure or don't have enough information, say so.
            Always remind users that this is for informational purposes only and they should consult with a healthcare professional.

            RESPONSE:"""

            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful medical assistant analyzing lab reports."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=500,
                temperature=0.7
            )

            return response.choices[0].message.content

        except Exception as e:
            return f"Error getting response: {str(e)}"


def main():
    """Main Streamlit application"""

    st.markdown("<h1 class='main-header'>🏥 Medical Report Analyzer</h1>", unsafe_allow_html=True)

    # Check Tesseract status
    processor = MedicalReportProcessor()

    # Display Tesseract status
    if not st.session_state.tesseract_found:
        st.markdown("""
        <div class="warning-box">
        <h3>⚠️ Tesseract OCR Not Found</h3>
        <p>OCR functionality is limited. You can still:</p>
        <ul>
            <li>Upload text-based PDFs (PyMuPDF will extract text directly)</li>
            <li>Use manual data entry for analysis</li>
            <li>View sample reports</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

        # Installation instructions
        st.markdown(install_tesseract_instructions(), unsafe_allow_html=True)

        # Manual path input
        st.subheader("Manual Tesseract Path Configuration")
        col1, col2 = st.columns([3, 1])
        with col1:
            manual_path = st.text_input(
                "Enter Tesseract executable path:",
                value=st.session_state.manual_ocr_path,
                placeholder="e.g., C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
            )
        with col2:
            if st.button("Set Path", use_container_width=True):
                if manual_path and os.path.exists(manual_path):
                    st.session_state.manual_ocr_path = manual_path
                    st.success("Path set! Reloading...")
                    st.rerun()
                else:
                    st.error("Invalid path!")

    else:
        st.markdown("""
        <div class="success-box">
        <h3>✅ Tesseract OCR Found</h3>
        <p>OCR functionality is fully available for image processing.</p>
        </div>
        """, unsafe_allow_html=True)

    # Sidebar for settings and information
    with st.sidebar:
        st.header("⚙️ Settings")

        # PDF Processing Method Selection
        st.subheader("PDF Processing")
        processing_method = st.radio(
            "Choose PDF processing method:",
            ["PyMuPDF (Recommended - Works without OCR)", "Manual Data Entry"],
            index=0
        )
        st.session_state.use_pymupdf = processing_method.startswith("PyMuPDF")

        # File upload
        uploaded_file = st.file_uploader(
            "Upload Medical Report",
            type=['pdf', 'png', 'jpg', 'jpeg'],
            help="Upload your medical report in PDF or image format"
        )

        st.header("📊 Reference Ranges")
        st.info("Customize reference ranges if needed:")

        # Editable reference ranges
        with st.expander("Edit Reference Ranges"):
            for test, ranges in st.session_state.reference_ranges.items():
                col1, col2 = st.columns(2)
                with col1:
                    new_min = st.number_input(
                        f"Min {test}",
                        value=float(ranges['min']),
                        key=f"min_{test}"
                    )
                with col2:
                    new_max = st.number_input(
                        f"Max {test}",
                        value=float(ranges['max']),
                        key=f"max_{test}"
                    )
                st.session_state.reference_ranges[test]['min'] = new_min
                st.session_state.reference_ranges[test]['max'] = new_max

        st.header("ℹ️ Information")
        st.markdown("""
        This tool analyzes medical reports by:
        1. Extracting text from PDF/PNG files
        2. Parsing medical test values
        3. Comparing against reference ranges
        4. Providing analysis and visualizations

        ⚠️ **Disclaimer**: This tool is for informational purposes only. Always consult with a healthcare professional for medical advice.
        """)

        # Quick test button
        if st.button("Test Tesseract Installation"):
            try:
                import pytesseract
                version = pytesseract.get_tesseract_version()
                st.success(f"✅ Tesseract found: {version}")
            except:
                st.error("❌ Tesseract not found or not in PATH")

    # Main content area
    if uploaded_file is not None:
        # Process uploaded file
        with st.spinner("Processing medical report..."):
            # Save uploaded file temporarily
            file_ext = os.path.splitext(uploaded_file.name)[1].lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name

            # Extract text based on file type
            if file_ext == '.pdf':
                extracted_text = processor.extract_text_with_pymupdf(tmp_path)
            else:
                extracted_text = processor.extract_text_from_image(tmp_path)

            st.session_state.extracted_text = extracted_text

            # Parse medical values
            medical_values = {}
            if extracted_text and not extracted_text.startswith("["):
                medical_values = processor.parse_medical_values(extracted_text)

            # Display processing info
            st.success(f"✅ Successfully processed {uploaded_file.name}")

            if medical_values:
                st.info(f"📊 Found {len(medical_values)} medical test values")

                # Analyze values
                analyzer = MedicalAnalyzer()
                analysis_results = analyzer.analyze_values(medical_values, st.session_state.reference_ranges)
                st.session_state.analyzed_results = analysis_results
            else:
                st.warning("No medical test values could be automatically parsed from the document.")
                st.session_state.analyzed_results = {
                    'normal': [],
                    'abnormal': [],
                    'critical_low': [],
                    'critical_high': [],
                    'summary': 'No medical test values found in the document.',
                    'details': []
                }

            # Clean up temporary file
            try:
                os.unlink(tmp_path)
            except:
                pass

        # Manual data entry option
        st.markdown("### Manual Data Entry")
        st.markdown("Enter test values manually if automatic parsing didn't work:")

        col1, col2 = st.columns(2)
        manual_values = {}

        with col1:
            selected_tests = st.multiselect(
                "Select tests to enter:",
                list(st.session_state.reference_ranges.keys()),
                default=['hemoglobin', 'glucose', 'wbc'] if not medical_values else []
            )

        with col2:
            for test in selected_tests:
                ref = st.session_state.reference_ranges[test]
                value = st.number_input(
                    f"{test.upper().replace('_', ' ')} ({ref['unit']})",
                    value=ref['min'],
                    min_value=0.0,
                    max_value=1000.0,
                    key=f"manual_{test}"
                )
                manual_values[test] = value

        if st.button("Analyze Manual Entries", type="primary") and manual_values:
            analyzer = MedicalAnalyzer()
            analysis_results = analyzer.analyze_values(manual_values, st.session_state.reference_ranges)
            st.session_state.analyzed_results = analysis_results
            medical_values = manual_values
            st.rerun()

        # Only show analysis tabs if we have results
        if medical_values or st.session_state.analyzed_results.get('details'):
            # Create tabs for different views
            tab1, tab2, tab3, tab4 = st.tabs(["📋 Summary", "📊 Analysis", "📈 Visualizations", "💬 Ask Questions"])

            with tab1:
                st.markdown("<h2 class='sub-header'>Report Summary</h2>", unsafe_allow_html=True)

                # Display summary
                analysis_results = st.session_state.analyzed_results
                st.markdown(f"### {analysis_results['summary']}")

                # Overall status indicator
                if analysis_results['abnormal'] or analysis_results['critical_low'] or analysis_results[
                    'critical_high']:
                    st.error("⚠️ Abnormalities Detected")
                else:
                    st.success("✅ All values are normal")

                # Detailed table
                if analysis_results['details']:
                    st.markdown("### Detailed Results")

                    # Create DataFrame for display
                    df_details = pd.DataFrame(analysis_results['details'])

                    # Format display
                    for i, row in df_details.iterrows():
                        with st.container():
                            col1, col2, col3, col4 = st.columns([2, 1, 2, 1])
                            with col1:
                                st.markdown(f"**{row['test']}**")
                            with col2:
                                value_str = f"{row['value']} {row['unit']}"
                                if row['status'] == 'NORMAL':
                                    st.markdown(f"<span class='normal-value'>{value_str}</span>",
                                                unsafe_allow_html=True)
                                elif 'CRITICAL' in row['status']:
                                    st.markdown(f"<span class='abnormal-value'>{value_str}</span>",
                                                unsafe_allow_html=True)
                                else:
                                    st.markdown(f"<span class='warning-value'>{value_str}</span>",
                                                unsafe_allow_html=True)
                            with col3:
                                st.markdown(f"Reference: {row['reference']}")
                            with col4:
                                status_color = {
                                    'NORMAL': '🟢',
                                    'LOW': '🟡',
                                    'HIGH': '🟡',
                                    'CRITICALLY LOW': '🔴',
                                    'CRITICALLY HIGH': '🔴'
                                }
                                st.markdown(f"{status_color.get(row['status'], '⚪')} {row['status']}")

                            st.divider()

            with tab2:
                st.markdown("<h2 class='sub-header'>Detailed Analysis</h2>", unsafe_allow_html=True)

                analysis_results = st.session_state.analyzed_results

                # Show abnormalities if any
                if analysis_results['abnormal'] or analysis_results['critical_low'] or analysis_results[
                    'critical_high']:
                    st.warning("### Abnormal Test Results")

                    # Show critical results first
                    if analysis_results['critical_low']:
                        with st.expander("🔴 Critically Low Values", expanded=True):
                            for test in analysis_results['critical_low']:
                                value = medical_values.get(test)
                                ref = st.session_state.reference_ranges.get(test, {})
                                st.markdown(f"""
                                **{test.upper().replace('_', ' ')}**: {value} {ref.get('unit', '')}
                                * Below reference range: {ref.get('min', 'N/A')} - {ref.get('max', 'N/A')}
                                * **Action Required**: Consult healthcare provider immediately
                                """)

                    if analysis_results['critical_high']:
                        with st.expander("🔴 Critically High Values", expanded=True):
                            for test in analysis_results['critical_high']:
                                value = medical_values.get(test)
                                ref = st.session_state.reference_ranges.get(test, {})
                                st.markdown(f"""
                                **{test.upper().replace('_', ' ')}**: {value} {ref.get('unit', '')}
                                * Above reference range: {ref.get('min', 'N/A')} - {ref.get('max', 'N/A')}
                                * **Action Required**: Consult healthcare provider immediately
                                """)

                    # Show other abnormalities
                    if analysis_results['abnormal']:
                        with st.expander("🟡 Other Abnormal Values", expanded=True):
                            for test in analysis_results['abnormal']:
                                value = medical_values.get(test)
                                ref = st.session_state.reference_ranges.get(test, {})
                                st.markdown(f"""
                                **{test.upper().replace('_', ' ')}**: {value} {ref.get('unit', '')}
                                * Outside reference range: {ref.get('min', 'N/A')} - {ref.get('max', 'N/A')}
                                * **Recommendation**: Monitor and discuss with healthcare provider
                                """)

                # Show normal results
                if analysis_results['normal']:
                    with st.expander("🟢 Normal Values", expanded=True):
                        cols = st.columns(3)
                        for i, test in enumerate(analysis_results['normal']):
                            with cols[i % 3]:
                                value = medical_values.get(test)
                                ref = st.session_state.reference_ranges.get(test, {})
                                st.metric(
                                    label=test.upper().replace('_', ' '),
                                    value=f"{value} {ref.get('unit', '')}",
                                    delta="Normal"
                                )

            with tab3:
                st.markdown("<h2 class='sub-header'>Visualizations</h2>", unsafe_allow_html=True)

                analysis_results = st.session_state.analyzed_results

                if medical_values and analysis_results['details']:
                    visualizer = ReportVisualizer()

                    # Individual gauge charts for key metrics
                    st.markdown("### Key Metrics")
                    key_metrics = ['hemoglobin', 'wbc', 'glucose', 'cholesterol_total']
                    available_metrics = [m for m in key_metrics if m in medical_values]

                    if available_metrics:
                        cols = st.columns(2)
                        for i, metric in enumerate(available_metrics):
                            if metric in st.session_state.reference_ranges:
                                with cols[i % 2]:
                                    ref = st.session_state.reference_ranges[metric]
                                    fig = visualizer.create_gauge_chart(
                                        medical_values[metric],
                                        ref['min'],
                                        ref['max'],
                                        metric.upper().replace('_', ' ')
                                    )
                                    st.plotly_chart(fig, use_container_width=True)

                    # Comparison chart
                    st.markdown("### All Test Values")
                    fig_comparison = visualizer.create_comparison_chart(
                        analysis_results,
                        st.session_state.reference_ranges
                    )
                    st.plotly_chart(fig_comparison, use_container_width=True)

                    # Statistics
                    st.markdown("### Statistics")
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Tests", len(medical_values))
                    with col2:
                        st.metric("Normal", len(analysis_results['normal']))
                    with col3:
                        st.metric("Abnormal", len(analysis_results['abnormal']) +
                                  len(analysis_results['critical_low']) +
                                  len(analysis_results['critical_high']))
                else:
                    st.info("No data available for visualization")

            with tab4:
                st.markdown("<h2 class='sub-header'>Ask Questions About Your Report</h2>", unsafe_allow_html=True)

                # Initialize chatbot
                chatbot = MedicalChatbot()

                # Prepare context for chatbot
                context = {
                    'extracted_text': st.session_state.extracted_text[:2000],
                    'medical_values': medical_values,
                    'analysis_results': st.session_state.analyzed_results,
                    'reference_ranges': st.session_state.reference_ranges
                }

                # Display chat history
                for message in st.session_state.chat_history:
                    with st.chat_message(message["role"]):
                        st.markdown(message["content"])

                # Chat input
                if prompt := st.chat_input("Ask a question about your medical report..."):
                    # Add user message to chat history
                    st.session_state.chat_history.append({"role": "user", "content": prompt})

                    # Display user message
                    with st.chat_message("user"):
                        st.markdown(prompt)

                    # Get chatbot response
                    with st.chat_message("assistant"):
                        with st.spinner("Analyzing..."):
                            response = chatbot.get_response(prompt, json.dumps(context, indent=2))
                            st.markdown(response)

                    # Add assistant response to chat history
                    st.session_state.chat_history.append({"role": "assistant", "content": response})

                # Clear chat button
                if st.button("Clear Chat History"):
                    st.session_state.chat_history = []
                    st.rerun()

        # Raw data view
        with st.expander("View Extracted Text"):
            st.text_area("Text Content", st.session_state.extracted_text, height=300)

    else:
        # Welcome screen
        st.markdown("""
        ## Welcome to the Medical Report Analyzer

        ### Key Features:
        - 📄 **PDF Processing**: Works with text-based PDFs even without OCR
        - 🖼️ **Image Processing**: OCR for images (requires Tesseract installation)
        - 📊 **Smart Analysis**: Compares values against medical reference ranges
        - 📈 **Visualizations**: Interactive charts and graphs
        - 💬 **AI Assistant**: Ask questions about your report

        ### How to Get Started:
        1. **Install Tesseract OCR** (optional, for image processing)
        2. Upload your medical report
        3. View automatic analysis or enter values manually
        4. Explore results through different tabs

        ### Sample Data Available:
        Try the "View Sample Analysis" button below to see how it works.
        """)

        # Sample data
        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            if st.button("📋 View Sample Analysis", use_container_width=True):
                sample_values = {
                    'hemoglobin': 15.5,
                    'wbc': 8.2,
                    'glucose': 95,
                    'cholesterol_total': 185,
                    'creatinine': 1.1,
                    'sodium': 140
                }

                analyzer = MedicalAnalyzer()
                sample_results = analyzer.analyze_values(sample_values, st.session_state.reference_ranges)

                st.session_state.analyzed_results = sample_results
                st.session_state.extracted_text = "[Sample Medical Report]\nHemoglobin: 15.5 g/dL\nWBC: 8.2 thousand/μL\nGlucose: 95 mg/dL\nCholesterol: 185 mg/dL\nCreatinine: 1.1 mg/dL\nSodium: 140 mEq/L"
                st.success("Sample analysis loaded! Explore the tabs above.")
                st.rerun()

        with col2:
            if st.button("🔄 Reset Application", use_container_width=True):
                for key in ['extracted_text', 'analyzed_results', 'chat_history', 'manual_ocr_path']:
                    if key in st.session_state:
                        del st.session_state[key]
                st.rerun()

        # Quick tips
        st.markdown("---")
        st.markdown("""
        ### 💡 Quick Tips:
        - Text-based PDFs work best without OCR installation
        - For scanned documents/images, install Tesseract OCR
        - You can always enter test values manually
        - Reference ranges can be customized in the sidebar
        """)


if __name__ == "__main__":
    main()