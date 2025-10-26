"""
Web scraper for dhammatalks.org evening talks with transcripts.

This module scrapes Thanissaro Bhikkhu's evening talks that have
associated human transcriptions from dhammatalks.org.
"""

import re
import asyncio
from pathlib import Path
from datetime import datetime
from urllib.parse import urljoin, urlparse

import httpx
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm


class DhammaTalksScraper:
    def __init__(self, base_url: str = "https://www.dhammatalks.org"):
        self.base_url = base_url
        self.evening_talks_url = urljoin(base_url, "/audio/evening/")
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (compatible; DhammaTalksScraper/1.0)'
        })
        
    def _parse_talk_entry(self, li_element: BeautifulSoup) -> dict | None:
        """
        Parse a single talk entry from the HTML list item.
        
        Returns:
            dict with talk info if transcript exists, None otherwise
        """
        talk_info = {}
        
        # Find all links in the list item
        links = li_element.find_all('a')
        button_links = li_element.find_all('button')
        
        # Look for transcript indication
        has_transcript = False
        talk_link = None
        mp3_link = None
        
        for link in links:
            href = link.get('href', '')
            title = link.get('title', '')
            
            # Check if this link indicates a transcript
            if 'view transcript' in title.lower():
                has_transcript = True
                talk_link = href
            elif href.endswith('.mp3'):
                mp3_link = href
            elif href.endswith('.html') and not talk_link:
                talk_link = href

        if mp3_link is None:
            for button in button_links:
                if button.get('data-link', '').endswith('.mp3'):
                    mp3_link = button.get('data-link')
                    break

        prev_links = links

        if not has_transcript:
            return None

        # Extract date and title from the talk link
        if talk_link:
            # Pattern: YYMMDD-talk-title.html or MMDD##-talk-title.html
            match = re.search(r'/(\d{4,6})n?[0-9a-zA-Z]?-(.+?)\.html', talk_link)
            if match:
                date_str = match.group(1)
                title_slug = match.group(2)
                
                # Parse date
                try:
                    if len(date_str) == 6:
                        # Full YYMMDD format
                        year = 2000 + int(date_str[:2])
                        if year > datetime.now().year:
                            year -= 100  # Handle dates like 95 (1995)
                        month = int(date_str[2:4])
                        day = int(date_str[4:6])
                    else:
                        # MMDD## format
                        year = datetime.now().year  # Use current year
                        month = int(date_str[:2])
                        day = int(date_str[2:4])
                    talk_date = datetime(year, month, day)
                except ValueError:
                    return None
                    
                talk_info['date'] = talk_date
                talk_info['date_str'] = date_str
                talk_info['title_slug'] = title_slug
                talk_info['talk_url'] = urljoin(self.base_url, talk_link)
                talk_info['mp3_url'] = urljoin(self.base_url, mp3_link) if mp3_link else None
                
                # Extract clean title from text
                text = li_element.get_text(strip=True)
                # Remove date and other metadata
                title_match = re.search(r':\s*(.+?)(?:\s*\[|$)', text)
                if title_match:
                    talk_info['title'] = title_match.group(1).strip()
                else:
                    talk_info['title'] = title_slug.replace('-', ' ').title()
                    
                if mp3_link is None:
                    print(f"{talk_link} has transcript but no mp3 link")
                    print(prev_links)

                return talk_info

        assert not has_transcript, f"{talk_link} has transcript but not parsed"

        return None

    def get_all_talks_with_transcripts_in_year(self, year: int) -> list[dict]:
        """
        Get all talks with transcripts for a given year.
        
        Args:
            year: Year to get talks for
            
        Returns:
            list of talk info dictionaries
        """
        response = self.session.get(self.evening_talks_url + f"{year}/")
        response.raise_for_status()
        
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Find all talk entries (in list items)
        talk_entries = soup.find_all('li')
        
        talks = []
        for entry in talk_entries:
            talk_info = self._parse_talk_entry(entry)
            if talk_info:
                talks.append(talk_info)
                
        print(f"Found {len(talks)} talks with transcripts in {year}")
        return talks  
        
    def get_all_talks_with_transcripts(self) -> list[dict]:
        """
        Scrape all evening talks that have transcripts.
        
        Returns:
            list of talk info dictionaries
        """
        talks = []
        for year in range(2000, datetime.now().year + 1):
            talks.extend(self.get_all_talks_with_transcripts_in_year(year))
        return talks
        
    
    def get_transcript(self, talk_url: str) -> str | None:
        """
        Fetch transcript from a talk page.
        
        Args:
            talk_url: URL of the talk page
            
        Returns:
            Transcript text or None if not found
        """
        response = self.session.get(talk_url)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')

        # Check if there is a link to the full transcript
        full_transcript_link = None
        for link in soup.find_all('a'):
            if 'full transcript' in link.get_text().lower():
                full_transcript_link = urljoin(talk_url, link.get('href', ''))
                break

        # If not, fetch content from the transcript element
        if not full_transcript_link:
            transcript_div = soup.find('div', class_='transcript')
            try:
                return transcript_div.get_text().replace('\n', ' ')
            except:
                print(f"Error fetching transcript from {talk_url}")
                return None
        else:
            response = self.session.get(full_transcript_link)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')
            transcript_div = soup.find('div', id='content')
            p_elements = transcript_div.find_all('p')
            return ' '.join([p.get_text(separator=' ') for p in p_elements])
        
    def download_audio(self, mp3_url: str, output_path: Path) -> bool:
        """
        Download audio file.
        
        Args:
            mp3_url: URL of the MP3 file
            output_path: Path to save the file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            response = self.session.get(mp3_url, stream=True)
            response.raise_for_status()
            
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            total_size = int(response.headers.get('content-length', 0))
            with open(output_path, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True, desc=output_path.name) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                        pbar.update(len(chunk))
                        
            return True
        except Exception as e:
            print(f"Error downloading {mp3_url}: {e}")
            return False
            
    async def scrape_talk_async(self, talk_info: dict, data_dir: Path) -> dict:
        """
        Asynchronously scrape a single talk (transcript + audio).
        
        Args:
            talk_info: Talk information dictionary
            data_dir: Base directory for data storage
            
        Returns:
            Updated talk info with file paths
        """
        date_str = talk_info['date'].strftime('%y%m%d')
        
        # Create paths
        audio_path = data_dir / 'audio' / f"{date_str}_{talk_info['title_slug']}.mp3"
        transcript_path = data_dir / 'transcripts' / f"{date_str}_{talk_info['title_slug']}.txt"
        
        # Check if already downloaded
        if audio_path.exists() and transcript_path.exists():
            talk_info['audio_path'] = str(audio_path)
            talk_info['transcript_path'] = str(transcript_path)
            talk_info['status'] = 'cached'
            return talk_info
            
        # Get transcript
        transcript = self.get_transcript(talk_info['talk_url'])
        if not transcript:
            talk_info['status'] = 'no_transcript'
            return talk_info
            
        # Save transcript
        transcript_path.parent.mkdir(parents=True, exist_ok=True)
        with open(transcript_path, 'w', encoding='utf-8') as f:
            f.write(transcript)
            
        # Download audio if URL available
        if talk_info.get('mp3_url'):
            success = self.download_audio(talk_info['mp3_url'], audio_path)
            if not success:
                talk_info['status'] = 'audio_failed'
                return talk_info
        else:
            talk_info['status'] = 'no_audio_url'
            return talk_info
            
        talk_info['audio_path'] = str(audio_path)
        talk_info['transcript_path'] = str(transcript_path)
        talk_info['status'] = 'success'
        
        # Be respectful - add delay
        await asyncio.sleep(1)
        
        return talk_info
        
    def scrape_all_talks(self, data_dir: Path, limit: int | None = None) -> list[dict]:
        """
        Scrape all talks with transcripts.
        
        Args:
            data_dir: Directory to save data
            limit: Maximum number of talks to scrape
            
        Returns:
            list of talk info dictionaries with download status
        """
        talks = self.get_all_talks_with_transcripts()
        
        if limit:
            talks = talks[:limit]
            
        print(f"Scraping {len(talks)} talks...")
        
        # Process talks with progress bar
        results = []
        for talk in tqdm(talks, desc="Scraping talks"):
            result = asyncio.run(self.scrape_talk_async(talk, data_dir))
            results.append(result)
            
        # Summary
        success_count = sum(1 for r in results if r.get('status') == 'success')
        cached_count = sum(1 for r in results if r.get('status') == 'cached')
        failed_count = len(results) - success_count - cached_count
        
        print(f"\nScraping complete:")
        print(f"  Success: {success_count}")
        print(f"  Cached: {cached_count}")
        print(f"  Failed: {failed_count}")
        
        return results


if __name__ == "__main__":
    # Example usage
    scraper = DhammaTalksScraper()
    
    # Test getting talks list
    talks = scraper.get_all_talks_with_transcripts()
    print(f"Found {len(talks)} talks with transcripts")
    
    if talks:
        print(f"\nFirst talk: {talks[0]['title']} ({talks[0]['date']})")
        print(f"URL: {talks[0]['talk_url']}")