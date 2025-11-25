from youtube_extractor import YouTubeAudioExtractor
from openai_analyzer import OpenAIAudioAnalyzer
import json
from datetime import timedelta

class SongSegmenter:
    def __init__(self, openai_api_key):
        self.audio_extractor = YouTubeAudioExtractor()
        self.ai_analyzer = OpenAIAudioAnalyzer(openai_api_key)
    
    def segment_video(self, youtube_url):
        """Main function to segment a YouTube video into songs"""
        try:
            print("🎬 Starting YouTube song segmentation...")
            print(f"🔗 URL: {youtube_url}")
            
            # Step 1: Download audio
            audio_file, title, duration = self.audio_extractor.download_audio(youtube_url)
            if not audio_file:
                return None
            
            print(f"✅ Audio downloaded: {audio_file}")
            
            # Step 2: Analyze audio features
            print("🎵 Analyzing audio features...")
            audio_features, sample_rate = self.audio_extractor.analyze_audio_features(audio_file)
            
            # Step 3: Detect potential boundaries
            potential_boundaries = self.audio_extractor.detect_potential_boundaries(
                audio_features, sample_rate, duration
            )
            
            print(f"🎯 Detected {len(potential_boundaries)} potential song boundaries")
            
            # Step 4: Transcribe with Whisper
            transcript = self.ai_analyzer.transcribe_with_timestamps(audio_file)
            
            # Step 5: AI analysis of transcript
            songs = self.ai_analyzer.analyze_transcript_for_songs(transcript, potential_boundaries)
            
            # Step 6: Enhance detection with audio features
            final_songs = self.ai_analyzer.enhance_song_detection(songs, audio_features, duration)
            
            # Step 7: Format results
            result = {
                'video_info': {
                    'title': title,
                    'duration': duration,
                    'url': youtube_url
                },
                'songs': final_songs,
                'audio_boundaries': potential_boundaries
            }
            
            return result
            
        except Exception as e:
            print(f"❌ Error in segmentation: {e}")
            return None
        finally:
            # Cleanup temporary files
            self.audio_extractor.cleanup()
    
    def print_timestamps(self, result):
        """Print song timestamps in a readable format"""
        if not result or not result.get('songs'):
            print("❌ No songs detected")
            return
        
        print("\n" + "="*60)
        print(f"📺 VIDEO: {result['video_info']['title']}")
        print(f"⏱️  DURATION: {self._format_duration(result['video_info']['duration'])}")
        print("="*60)
        print("\n🎵 SONG SEGMENTS:")
        print("-" * 40)
        
        songs = result['songs']
        for i, song in enumerate(songs, 1):
            start_time = song.get('start_time', 0)
            title = song.get('title', f'Unknown Song {i}')
            artist = song.get('artist', 'Unknown Artist')
            confidence = song.get('confidence', 0)
            
            # Calculate end time (next song's start or video end)
            if i < len(songs):
                end_time = songs[i]['start_time']
            else:
                end_time = result['video_info']['duration']
            
            duration = end_time - start_time
            
            print(f"{i:2d}. {self._format_time(start_time)} - {self._format_time(end_time)} "
                  f"[{self._format_duration(duration)}]")
            print(f"    🎤 {title}")
            if artist != 'Unknown Artist':
                print(f"    👤 {artist}")
            print(f"    📊 Confidence: {confidence:.1%}")
            
            if song.get('reasoning'):
                print(f"    💭 {song['reasoning']}")
            print()
        
        # Show potential boundaries that weren't used
        used_times = set(song['start_time'] for song in songs)
        unused_boundaries = [b for b in result.get('audio_boundaries', []) 
                           if not any(abs(b['time'] - t) < 5 for t in used_times)]
        
        if unused_boundaries:
            print("\n🔍 OTHER DETECTED BOUNDARIES:")
            print("-" * 40)
            for boundary in unused_boundaries[:5]:  # Show top 5
                print(f"    {self._format_time(boundary['time'])} - "
                      f"{boundary['type']} (confidence: {boundary['confidence']:.1%})")
    
    def export_timestamps(self, result, output_file):
        """Export timestamps to various formats"""
        if not result or not result.get('songs'):
            print("❌ No songs to export")
            return
        
        # Export as JSON
        json_file = output_file.replace('.txt', '.json')
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        # Export as readable text
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(f"Song Timestamps for: {result['video_info']['title']}\n")
            f.write(f"URL: {result['video_info']['url']}\n")
            f.write(f"Duration: {self._format_duration(result['video_info']['duration'])}\n")
            f.write("="*60 + "\n\n")
            
            for i, song in enumerate(result['songs'], 1):
                start_time = song.get('start_time', 0)
                title = song.get('title', f'Unknown Song {i}')
                artist = song.get('artist', 'Unknown Artist')
                
                f.write(f"{i:2d}. {self._format_time(start_time)} - {title}")
                if artist != 'Unknown Artist':
                    f.write(f" by {artist}")
                f.write("\n")
        
        # Export as YouTube chapters format
        chapters_file = output_file.replace('.txt', '_chapters.txt')
        with open(chapters_file, 'w', encoding='utf-8') as f:
            f.write("YouTube Chapters Format (paste in video description):\n\n")
            for i, song in enumerate(result['songs'], 1):
                start_time = song.get('start_time', 0)
                title = song.get('title', f'Song {i}')
                f.write(f"{self._format_time(start_time)} {title}\n")
        
        print(f"✅ Exported to:")
        print(f"   📄 {output_file}")
        print(f"   📋 {json_file}")
        print(f"   📺 {chapters_file}")
    
    def _format_time(self, seconds):
        """Format seconds as MM:SS"""
        minutes = int(seconds // 60)
        seconds = int(seconds % 60)
        return f"{minutes:02d}:{seconds:02d}"
    
    def _format_duration(self, seconds):
        """Format duration in a readable way"""
        if seconds < 60:
            return f"{int(seconds)}s"
        elif seconds < 3600:
            minutes = int(seconds // 60)
            seconds = int(seconds % 60)
            return f"{minutes}m {seconds}s"
        else:
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            return f"{hours}h {minutes}m"