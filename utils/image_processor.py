from PIL import Image, ImageEnhance
import pytesseract


class ImageProcessor:
    @staticmethod
    def preprocess_image(image_path):
        """Preprocess image for better OCR results"""
        image = Image.open(image_path)

        # Convert to grayscale
        image = image.convert('L')

        # Enhance contrast
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(2)

        # Enhance sharpness
        enhancer = ImageEnhance.Sharpness(image)
        image = enhancer.enhance(2)

        return image

    @staticmethod
    def extract_text_from_image(image_path, preprocess=True):
        """Extract text from image with optional preprocessing"""
        if preprocess:
            image = ImageProcessor.preprocess_image(image_path)
        else:
            image = Image.open(image_path)

        # Custom OCR configuration
        custom_config = r'--oem 3 --psm 6'
        text = pytesseract.image_to_string(image, config=custom_config)

        return text