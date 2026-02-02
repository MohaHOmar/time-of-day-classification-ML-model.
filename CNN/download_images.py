import requests
from bs4 import BeautifulSoup
from PIL import Image
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse, urljoin
import pandas as pd
import time
import logging
from typing import List, Dict, Optional, Tuple

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ImageDownloader:
    """
    A robust image downloader that handles direct images, webpages,
    and various edge cases for ML dataset preparation.
    """
    
    def __init__(
        self,
        output_dir: str = "downloaded_images",
        timeout: int = 10,
        max_retries: int = 3,
        delay_between_requests: float = 0.5
    ):
        """
        Initialize the ImageDownloader.
        
        Args:
            output_dir: Directory to save downloaded images
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
            delay_between_requests: Delay between requests to be polite
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.max_retries = max_retries
        self.delay = delay_between_requests
        
        # User-Agent header to avoid blocking
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        
        # Track results
        self.results = []
        
        # Common image extensions
        self.image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.webp', '.bmp', '.tiff', '.svg'}
    
    def is_direct_image_url(self, url: str) -> bool:
        """Check if URL points directly to an image file."""
        parsed = urlparse(url.lower())
        path = parsed.path
        return any(path.endswith(ext) for ext in self.image_extensions)
    
    def extract_image_from_webpage(self, url: str, html_content: str) -> Optional[str]:
        """
        Extract the main image URL from a webpage.
        Handles Wikimedia and other common patterns.
        """
        try:
            soup = BeautifulSoup(html_content, 'html.parser')
            
            # Strategy 1: Wikimedia file pages
            if 'wikimedia.org' in url or 'wikipedia.org' in url:
                # Look for the full resolution image link
                fullres = soup.find('a', {'class': 'internal'})
                if fullres and fullres.get('href'):
                    img_url = fullres['href']
                    if img_url.startswith('//'):
                        img_url = 'https:' + img_url
                    elif img_url.startswith('/'):
                        img_url = urljoin(url, img_url)
                    return img_url
                
                # Fallback: Look for div with class 'fullImageLink'
                full_img_div = soup.find('div', {'class': 'fullImageLink'})
                if full_img_div:
                    img_tag = full_img_div.find('a')
                    if img_tag and img_tag.get('href'):
                        img_url = img_tag['href']
                        if img_url.startswith('//'):
                            img_url = 'https:' + img_url
                        return img_url
            
            # Strategy 2: Open Graph image (og:image meta tag)
            og_image = soup.find('meta', property='og:image')
            if og_image and og_image.get('content'):
                return og_image['content']
            
            # Strategy 3: Largest image on page
            images = soup.find_all('img')
            if images:
                # Filter out small images (likely icons/logos)
                large_images = []
                for img in images:
                    src = img.get('src') or img.get('data-src')
                    if src:
                        # Skip data URIs and small images
                        if src.startswith('data:'):
                            continue
                        
                        # Make absolute URL
                        if src.startswith('//'):
                            src = 'https:' + src
                        elif src.startswith('/'):
                            src = urljoin(url, src)
                        elif not src.startswith('http'):
                            src = urljoin(url, src)
                        
                        large_images.append(src)
                
                if large_images:
                    return large_images[0]
            
            return None
            
        except Exception as e:
            logger.warning(f"Error extracting image from webpage: {e}")
            return None
    
    def fetch_content(self, url: str) -> Tuple[Optional[bytes], Optional[str], str]:
        """
        Fetch content from URL with retries.
        
        Returns:
            Tuple of (content_bytes, content_type, error_message)
        """
        for attempt in range(self.max_retries):
            try:
                response = requests.get(
                    url,
                    headers=self.headers,
                    timeout=self.timeout,
                    stream=True
                )
                response.raise_for_status()
                
                content_type = response.headers.get('Content-Type', '').lower()
                content = response.content
                
                return content, content_type, ""
                
            except requests.exceptions.RequestException as e:
                if attempt == self.max_retries - 1:
                    return None, None, str(e)
                time.sleep(self.delay * (attempt + 1))
        
        return None, None, "Max retries reached"
    
    def validate_image(self, content: bytes) -> Tuple[bool, Optional[str]]:
        """
        Validate that content is a valid image.
        
        Returns:
            Tuple of (is_valid, format)
        """
        try:
            img = Image.open(BytesIO(content))
            img.verify()  # Verify it's a valid image
            
            # Re-open for format detection (verify() closes the file)
            img = Image.open(BytesIO(content))
            return True, img.format.lower()
            
        except Exception as e:
            logger.debug(f"Image validation failed: {e}")
            return False, None
    
    def generate_filename(self, url: str, image_format: str, index: int) -> str:
        """Generate a unique filename for the image."""
        # Use format or default to jpg
        ext = image_format if image_format else 'jpg'
        
        # Simple sequential naming: image_00, image_01, image_02, etc.
        return f"image_{index:02d}.{ext}"
    
    def download_single_image(
        self,
        url: str,
        index: int,
        save: bool = True
    ) -> Dict:
        """
        Download a single image with full error handling.
        
        Args:
            url: The image URL
            index: Index in the dataset
            save: Whether to save the image to disk
            
        Returns:
            Dictionary with download results
        """
        result = {
            'index': index,
            'original_url': url,
            'success': False,
            'error': None,
            'image_url': None,
            'filepath': None,
            'format': None
        }
        
        try:
            # Step 1: Fetch initial content
            content, content_type, error = self.fetch_content(url)
            
            if error:
                result['error'] = f"Fetch failed: {error}"
                return result
            
            # Step 2: Determine if it's an image or webpage
            is_image = 'image' in content_type or self.is_direct_image_url(url)
            
            if not is_image:
                # It's a webpage - extract image URL
                try:
                    html_content = content.decode('utf-8', errors='ignore')
                    extracted_url = self.extract_image_from_webpage(url, html_content)
                    
                    if not extracted_url:
                        result['error'] = "No image found on webpage"
                        return result
                    
                    # Fetch the actual image
                    content, content_type, error = self.fetch_content(extracted_url)
                    if error:
                        result['error'] = f"Image fetch failed: {error}"
                        return result
                    
                    result['image_url'] = extracted_url
                    
                except Exception as e:
                    result['error'] = f"Webpage parsing failed: {e}"
                    return result
            else:
                result['image_url'] = url
            
            # Step 3: Validate image
            is_valid, img_format = self.validate_image(content)
            
            if not is_valid:
                result['error'] = "Invalid image content"
                return result
            
            result['format'] = img_format
            
            # Step 4: Save image
            if save:
                filename = self.generate_filename(url, img_format, index)
                filepath = self.output_dir / filename
                
                with open(filepath, 'wb') as f:
                    f.write(content)
                
                result['filepath'] = str(filepath)
            
            result['success'] = True
            logger.info(f"Successfully downloaded image {index}: {url}")
            
        except Exception as e:
            result['error'] = f"Unexpected error: {str(e)}"
            logger.error(f"Error downloading {url}: {e}")
        
        # Be polite - add delay between requests
        time.sleep(self.delay)
        
        return result
    
    def download_batch(
        self,
        urls: List[str],
        save: bool = True,
        start_index: int = 0
    ) -> pd.DataFrame:
        """
        Download a batch of images.
        
        Args:
            urls: List of image URLs
            save: Whether to save images to disk
            start_index: Starting index for filename generation
            
        Returns:
            DataFrame with download results
        """
        logger.info(f"Starting download of {len(urls)} images...")
        
        self.results = []
        
        for i, url in enumerate(urls):
            result = self.download_single_image(url, start_index + i, save)
            self.results.append(result)
            
            # Progress update every 10 images
            if (i + 1) % 10 == 0:
                success_count = sum(1 for r in self.results if r['success'])
                logger.info(f"Progress: {i + 1}/{len(urls)} - Success rate: {success_count}/{i + 1}")
        
        # Create results DataFrame
        df_results = pd.DataFrame(self.results)
        
        # Summary statistics
        total = len(df_results)
        successful = df_results['success'].sum()
        failed = total - successful
        
        logger.info(f"\n{'='*50}")
        logger.info(f"Download Complete!")
        logger.info(f"Total: {total} | Success: {successful} | Failed: {failed}")
        logger.info(f"Success rate: {successful/total*100:.1f}%")
        logger.info(f"Images saved to: {self.output_dir}")
        logger.info(f"{'='*50}\n")
        
        return df_results
    
    def download_from_dataframe(
        self,
        df: pd.DataFrame,
        url_column: str,
        save: bool = True
    ) -> pd.DataFrame:
        """
        Download images from a DataFrame column.
        
        Args:
            df: Input DataFrame
            url_column: Name of column containing URLs
            save: Whether to save images to disk
            
        Returns:
            Original DataFrame with download results merged
        """
        urls = df[url_column].tolist()
        # Start index from 0
        results_df = self.download_batch(urls, save, start_index=0)
        
        # Merge results back to original DataFrame
        df_with_results = df.copy()
        df_with_results = df_with_results.reset_index(drop=True)
        results_df = results_df.drop('original_url', axis=1)
        
        df_with_results = pd.concat([df_with_results, results_df], axis=1)
        
        return df_with_results


# Example usage
if __name__ == "__main__":
    # Read your CSV file
    print("Reading FinalData.csv...")
    df = pd.read_csv('FinalData.csv', encoding='iso-8859-1')
    
    print(f"Loaded {len(df)} rows from FinalData.csv")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst few rows:")
    print(df.head())
    
    # Initialize downloader
    downloader = ImageDownloader(
        output_dir="downloaded_images",
        delay_between_requests=0.5,
        max_retries=3
    )
    
    # Download all images from the 'Image URL' column
    print("\nStarting image downloads...")
    df_with_results = downloader.download_from_dataframe(df, 'Image URL')
    
    # Save results to a new CSV
    output_csv = 'FinalData_with_downloads.csv'
    df_with_results.to_csv(output_csv, index=False, encoding='utf-8')
    print(f"\nResults saved to: {output_csv}")
    
    # Display summary statistics
    print("\n" + "="*60)
    print("DOWNLOAD SUMMARY")
    print("="*60)
    print(f"Total images: {len(df_with_results)}")
    print(f"Successfully downloaded: {df_with_results['success'].sum()}")
    print(f"Failed: {(~df_with_results['success']).sum()}")
    print(f"Success rate: {df_with_results['success'].sum() / len(df_with_results) * 100:.1f}%")
    
    # Show breakdown by error type (if any failures)
    failed_df = df_with_results[~df_with_results['success']].copy()
    if len(failed_df) > 0:
        print("\n" + "="*60)
        print(f"INVALID/FAILED IMAGES: {len(failed_df)}")
        print("="*60)
        
        print("\nIndices of failed images:")
        failed_indices = failed_df['index'].tolist()
        print(failed_indices)
        
        print("\nFailure breakdown by error type:")
        error_counts = failed_df['error'].value_counts()
        print(error_counts)
        
        print(f"\nDetailed list of failed images:")
        print("-" * 60)
        for idx, row in failed_df.iterrows():
            img_url = row['Image URL'] if len(str(row['Image URL'])) <= 80 else str(row['Image URL'])[:77] + "..."
            print(f"Index {row['index']}: {img_url}")
            print(f"  Error: {row['error']}")
            print()
    else:
        print("\n✓ All images downloaded successfully!")
    
    # Show some successful downloads
    successful = df_with_results[df_with_results['success']]
    if len(successful) > 0:
        print(f"\nSample of successful downloads:")
        print(successful[['Image URL', 'filepath', 'format']].head())
    
    # Example: Preview images in Jupyter (if needed)
    # from IPython.display import Image as IPImage, display
    # 
    # print("\nPreviewing first 5 successful images:")
    # for filepath in successful['filepath'].head(5):
    #     display(IPImage(filepath, width=300))