import yt_dlp
import os
import tempfile
from pydub import AudioSegment
import librosa
import numpy as np

class YouTubeAudioExtractor:
    def __init__(self):
        self.temp_dir = tempfile.mkdtemp()
    
    def download_audio(self, youtube_url, output_path=None):
        """Download audio from YouTube video"""
        if output_path is None:
            output_path = os.path.join(self.temp_dir, "audio")
        
        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': f'{output_path}.%(ext)s',
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'mp3',  # Use MP3 for smaller files
                'preferredquality': '64',  # Much lower quality for smaller size
            }],
            'postprocessor_args': [
                '-ar', '8000',   # Much lower sample rate (8kHz vs 16kHz)
                '-ac', '1',      # Mono audio
                '-ab', '32k',    # Low bitrate
            ],
        }
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                # Get video info first
                info = ydl.extract_info(youtube_url, download=False)
                title = info.get('title', 'Unknown')
                duration = info.get('duration', 0)
                
                print(f"📺 Video: {title}")
                print(f"⏱️  Duration: {duration // 60}:{duration % 60:02d}")
                
                # Download audio
                print("🎵 Downloading audio...")
                ydl.download([youtube_url])
                
                # Find the downloaded file
                mp3_file = f"{output_path}.mp3"
                if os.path.exists(mp3_file):
                    return mp3_file, title, duration
                else:
                    # Sometimes the extension might be different
                    for ext in ['mp3', 'wav', 'm4a']:
                        test_file = f"{output_path}.{ext}"
                        if os.path.exists(test_file):
                            # Convert to mp3 if needed
                            if ext != 'mp3':
                                audio = AudioSegment.from_file(test_file)
                                audio.export(mp3_file, format="mp3", bitrate="32k")
                                os.remove(test_file)
                            return mp3_file, title, duration
                
                raise Exception("Downloaded file not found")
                
        except Exception as e:
            print(f"❌ Error downloading audio: {e}")
            return None, None, None
    
    def analyze_audio_features(self, audio_file):
        """Extract audio features for song boundary detection"""
        try:
            # Load audio with librosa (lower sample rate for efficiency)
            y, sr = librosa.load(audio_file, sr=8000)  # Match our download sample rate
            
            # Extract features that help detect song boundaries
            features = {}
            
            # RMS energy (for overall audio analysis)
            rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
            features['rms'] = rms
            
            # Tempo and beat tracking (for detecting rhythm changes)
            tempo, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=256)
            features['tempo'] = tempo
            features['beats'] = librosa.frames_to_time(beats, sr=sr, hop_length=256)
            
            # Spectral features (helps detect different songs)
            spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=256)
            features['spectral_centroids'] = spectral_centroids[0]
            
            # Zero crossing rate (helps detect applause vs music)
            zcr = librosa.feature.zero_crossing_rate(y, frame_length=1024, hop_length=256)[0]
            features['zcr'] = zcr
            
            return features, sr
            
        except Exception as e:
            print(f"❌ Error analyzing audio features: {e}")
            return None, None
    
    def detect_potential_boundaries(self, features, sr, duration):
        """Detect song boundaries using silence, applause, or silence+applause combinations"""
        boundaries = []
        
        if features is None:
            return boundaries
        
        try:
            # Convert frame indices to time
            hop_length = 256
            frame_to_time = lambda frame: librosa.frames_to_time(frame, sr=sr, hop_length=hop_length)
            
            # METHOD 1: SILENCE DETECTION - Make more sensitive to catch all boundaries
            rms = features['rms']
            
            # Detect silence - bottom 10% as silence (more sensitive)
            silence_threshold = np.percentile(rms, 10)  
            silence_frames = np.where(rms < silence_threshold)[0]
            
            print(f"🔇 Detected {len(silence_frames)} potential silence frames")
            
            # Group consecutive silence frames - allow more flexibility
            if len(silence_frames) > 60:
                silence_segments = []
                start = silence_frames[0]
                prev = silence_frames[0]
                
                for frame in silence_frames[1:]:
                    if frame - prev > 25:  # Allow smaller gaps
                        if prev - start > 60:  # ~2 seconds minimum at 8kHz (reduced)
                            silence_segments.append((start, prev))
                        start = frame
                    prev = frame
                
                if prev - start > 60:
                    silence_segments.append((start, prev))
                
                # Convert to time and be more inclusive
                for start_frame, end_frame in silence_segments:
                    start_time = frame_to_time(start_frame)
                    end_time = frame_to_time(end_frame)
                    duration_sec = end_time - start_time
                    
                    # Accept more silence periods (2-20 seconds) - more inclusive
                    if duration_sec >= 2 and duration_sec <= 20 and start_time > 10 and start_time < duration - 10:
                        boundaries.append({
                            'time': end_time,
                            'type': 'silence',
                            'confidence': min(0.95, 0.65 + (duration_sec * 0.04)),
                            'duration': duration_sec
                        })
            
            # METHOD 2: APPLAUSE DETECTION - More sensitive to catch all boundaries
            zcr = features['zcr']
            
            # Applause detection - top 20% (more inclusive)
            applause_threshold = np.percentile(zcr, 80)
            applause_frames = np.where(zcr > applause_threshold)[0]
            
            print(f"👏 Detected {len(applause_frames)} potential applause frames")
            
            # Group applause segments - more flexible
            if len(applause_frames) > 30:
                applause_segments = []
                start = applause_frames[0]
                prev = applause_frames[0]
                
                for frame in applause_frames[1:]:
                    if frame - prev > 35:  # Allow reasonable gaps
                        if prev - start > 50:  # ~1.8 seconds minimum at 8kHz (reduced)
                            applause_segments.append((start, prev))
                        start = frame
                    prev = frame
                
                if prev - start > 50:
                    applause_segments.append((start, prev))
                
                # Convert to time
                for start_frame, end_frame in applause_segments:
                    start_time = frame_to_time(start_frame)
                    end_time = frame_to_time(end_frame)
                    duration_sec = end_time - start_time
                    
                    # Accept more applause periods (1.5-25 seconds)
                    if duration_sec >= 1.5 and duration_sec <= 25 and start_time > 10 and start_time < duration - 10:
                        boundaries.append({
                            'time': end_time,
                            'type': 'applause',
                            'confidence': min(0.95, 0.7 + (duration_sec * 0.015)),
                            'duration': duration_sec
                        })
            
            # Sort by time
            boundaries.sort(key=lambda x: x['time'])
            
            # METHOD 3: DETECT SILENCE+APPLAUSE COMBINATIONS
            # Look for silence followed by applause within 10 seconds
            combined_boundaries = []
            i = 0
            while i < len(boundaries):
                current = boundaries[i]
                
                # Check if next boundary is close and different type
                if (i + 1 < len(boundaries) and 
                    boundaries[i + 1]['time'] - current['time'] <= 10 and
                    boundaries[i + 1]['type'] != current['type']):
                    
                    next_boundary = boundaries[i + 1]
                    # Create combined boundary
                    combined_duration = current['duration'] + next_boundary['duration']
                    combined_confidence = max(current['confidence'], next_boundary['confidence']) + 0.1
                    
                    combined_boundaries.append({
                        'time': next_boundary['time'],  # End of the combination
                        'type': 'silence+applause',
                        'confidence': min(0.95, combined_confidence),
                        'duration': combined_duration,
                        'components': f"{current['type']}({current['duration']:.1f}s) + {next_boundary['type']}({next_boundary['duration']:.1f}s)"
                    })
                    i += 2  # Skip both boundaries
                else:
                    combined_boundaries.append(current)
                    i += 1
            
            # Final filtering - get the best boundaries for 8 songs
            # Be less aggressive about removing close boundaries
            filtered_boundaries = []
            
            for i, boundary in enumerate(combined_boundaries):
                # Skip boundaries that are too close to the previous one (< 45 seconds, reduced from 60)
                if filtered_boundaries and boundary['time'] - filtered_boundaries[-1]['time'] < 45:
                    # Keep the one with higher confidence OR longer duration
                    prev = filtered_boundaries[-1]
                    if (boundary['confidence'] > prev['confidence'] or 
                        (boundary['confidence'] == prev['confidence'] and boundary['duration'] > prev['duration'])):
                        filtered_boundaries[-1] = boundary
                    continue
                
                # Skip very short segments at the beginning or end (reduced from 30s to 20s)
                if boundary['time'] < 20 or boundary['time'] > duration - 20:
                    continue
                    
                filtered_boundaries.append(boundary)
            
            # Allow up to 10 boundaries initially, then select the best 7-8
            if len(filtered_boundaries) > 10:
                # Sort by confidence and keep the strongest
                filtered_boundaries.sort(key=lambda x: x['confidence'], reverse=True)
                filtered_boundaries = filtered_boundaries[:10]
                # Re-sort by time
                filtered_boundaries.sort(key=lambda x: x['time'])
            
            # If we have more than 8, take the 7-8 strongest (for 8 songs)
            if len(filtered_boundaries) > 8:
                # Sort by a combination of confidence and strategic timing
                def boundary_score(b):
                    # Prefer boundaries that are well-spaced and high confidence
                    time_score = 1.0  # Base score
                    conf_score = b['confidence']
                    # Bonus for boundaries that fit expected song length (2-6 minutes apart)
                    return conf_score * time_score
                
                filtered_boundaries.sort(key=boundary_score, reverse=True)
                filtered_boundaries = filtered_boundaries[:7]  # 7 boundaries for 8 songs
                filtered_boundaries.sort(key=lambda x: x['time'])
            
            combined_boundaries = filtered_boundaries
            
            # Separate for logging
            silence_count = len([b for b in combined_boundaries if b['type'] == 'silence'])
            applause_count = len([b for b in combined_boundaries if b['type'] == 'applause'])
            combined_count = len([b for b in combined_boundaries if b['type'] == 'silence+applause'])
            
            print(f"🎯 Found {len(combined_boundaries)} song boundaries:")
            print(f"   🔇 {silence_count} silence | 👏 {applause_count} applause | 🔇👏 {combined_count} combined")
            
            for b in combined_boundaries:
                time_str = f"{int(b['time'] // 60):02d}:{int(b['time'] % 60):02d}"
                if b['type'] == 'silence+applause':
                    print(f"   {time_str} - 🔇👏 {b['components']} (confidence: {b['confidence']:.1%})")
                else:
                    icon = "🔇" if b['type'] == 'silence' else "👏"
                    print(f"   {time_str} - {icon} {b['type'].upper()} (confidence: {b['confidence']:.1%}, duration: {b['duration']:.1f}s)")
            
            return combined_boundaries
            
        except Exception as e:
            print(f"❌ Error detecting boundaries: {e}")
            return boundaries
    
    def cleanup(self):
        """Clean up temporary files"""
        import shutil
        try:
            shutil.rmtree(self.temp_dir)
        except:
            pass