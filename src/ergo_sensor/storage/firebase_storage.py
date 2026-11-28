import requests
import json
import base64
import time
import re

class FirebaseStorage:
    def __init__(self, storage_url):
        self.url = storage_url.rstrip('/')

    def _get_url(self, path):
        return f"{self.url}/{path.lstrip('/')}.json"

    @staticmethod
    def _file_key(filename):
        safe = re.sub(r'[^A-Za-z0-9_.-]', '_', filename)
        return safe.replace('.', '_')

    def _request(self, method, url, **kwargs):
        last_error = None
        for attempt in range(3):
            try:
                response = requests.request(method, url, timeout=15, **kwargs)
                if response.status_code < 500:
                    return response
                last_error = f"HTTP {response.status_code}"
            except requests.RequestException as exc:
                last_error = str(exc)
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
        return None

    def put_file(self, path, filename, file_bytes):
        try:
            b64_string = base64.b64encode(file_bytes).decode('utf-8')
            file_key = self._file_key(filename)
            target_url = self._get_url(f"{path}/{file_key}")
            payload = {
                'filename': filename,
                'data': b64_string,
                'timestamp': time.time()
            }
            res = self._request('PUT', target_url, json=payload)
            if res is None:
                print(f"[FirebaseStorage] Upload failed after retries: {filename}")
                return False
            if res.status_code == 200:
                print(f"[FirebaseStorage] Successfully uploaded {filename} to {path}/{file_key}")
                return True
            else:
                print(f"[FirebaseStorage] Failed to upload {filename}: status {res.status_code}, response: {res.text}")
        except Exception as e:
            print(f"[FirebaseStorage] Error uploading {filename}: {e}")
        return False

    def delete_file(self, path, filename):
        try:
            file_key = self._file_key(filename)
            target_url = self._get_url(f"{path}/{file_key}")
            res = self._request('DELETE', target_url)
            if res is None:
                return False
            if res.status_code == 200:
                print(f"[FirebaseStorage] Successfully deleted {filename} from {path}/{file_key}")
                return True
            else:
                print(f"[FirebaseStorage] Failed to delete {filename}: status {res.status_code}")
        except Exception as e:
            print(f"[FirebaseStorage] Error deleting {filename}: {e}")
        return False

    def get_file(self, path, filename):
        try:
            file_key = self._file_key(filename)
            target_url = self._get_url(f"{path}/{file_key}")
            res = self._request('GET', target_url)
            if res is None:
                return None
            if res.status_code == 200:
                data = res.json()
                if data and 'data' in data:
                    return base64.b64decode(data['data'])
            else:
                print(f"[FirebaseStorage] Failed to get {filename}: status {res.status_code}")
        except Exception as e:
            print(f"[FirebaseStorage] Error getting {filename}: {e}")
        return None

    def list_files(self, path):
        try:
            target_url = self._get_url(path)
            res = self._request('GET', target_url)
            if res is None:
                return []
            if res.status_code == 200:
                data = res.json()
                if data and isinstance(data, dict):
                    files = [v['filename'] for v in data.values() if isinstance(v, dict) and 'filename' in v]
                    files.sort(reverse=True)
                    return files
        except Exception as e:
            print(f"[FirebaseStorage] Error listing files under {path}: {e}")
        return []

    def get_files_metadata(self, path):
        try:
            target_url = self._get_url(path)
            res = self._request('GET', target_url)
            if res is None:
                return {}
            if res.status_code == 200:
                data = res.json()
                result = {}
                if data and isinstance(data, dict):
                    for k, v in data.items():
                        if isinstance(v, dict) and 'filename' in v:
                            size = 0
                            if 'data' in v:
                                # approximate size from base64 string
                                size = len(v['data']) * 3 // 4
                            result[v['filename']] = {
                                'timestamp': v.get('timestamp', time.time()),
                                'size': size
                            }
                return result
        except Exception as e:
            print(f"[FirebaseStorage] Error getting files metadata under {path}: {e}")
        return {}`n