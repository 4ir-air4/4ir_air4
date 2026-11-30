"""계류장 화면의 오래 걸리는 계산(사진 탐지, 차량 종류 맞히기, AI 자리 수)을 뒤에서 차례로 처리하는 대기열 (2026-11-27).

Streamlit 은 계산 도중 파일을 더 올리거나 버튼을 누르면 하던 계산을 끊고 처음부터 다시 돌린다.
그래서 계산을 화면 코드 밖의 작업 스레드로 옮겨, 한 번 시작한 계산은 끝까지 가고 화면은 결과만 가져다 쓴다.
- cpu 줄: YOLO 탐지·차량 종류 맞히기 (모델이 CPU 코어를 다 쓰므로 한 번에 하나씩 차례로)
- net 줄: Gemini 자리 수 추정 (인터넷 대기라 cpu 줄과 따로)
결과는 내용(사진 해시·설정)으로 만든 키로 저장하므로 같은 사진·설정은 다시 계산하지 않는다.
"""
import itertools
import queue
import threading
import time

STALE_SEC = 60          # 이 시간 동안 아무 화면도 기다리지 않은 대기 작업은 버린다 (설정을 바꿔 필요 없어진 작업)
KEEP = {"det": 24, "vt": 200, "ai": 200}   # 종류별로 남겨 둘 끝난 결과 수 (탐지 결과는 그림이 커서 적게)


class JobRunner:
    def __init__(self, lanes=("cpu", "net")):
        self.lock = threading.Lock()
        self.jobs = {}                 # 키 -> {status, done, total, result, error, wanted, label, lane, seq, finished}
        self.seq = itertools.count()
        self.queues = {}
        for name in lanes:
            q = queue.Queue()
            self.queues[name] = q
            threading.Thread(target=self._loop, args=(q,), name=f"apron-{name}", daemon=True).start()

    def submit(self, key, fn, lane="cpu", label="", retry=False):
        """fn(progress) 를 대기열에 넣는다. 이미 있으면(대기·진행·완료) 그대로 돌려준다. retry=True 면 실패한 작업을 다시 넣는다."""
        with self.lock:
            job = self.jobs.get(key)
            if job and (job["status"] != "error" or not retry):
                job["wanted"] = time.time()
                return job
            job = {"status": "queued", "done": 0, "total": 0, "result": None, "error": None, "wanted": time.time(),
                   "label": label, "lane": lane, "seq": next(self.seq), "finished": None}
            self.jobs[key] = job
        self.queues[lane].put((key, fn))
        return job

    def get(self, key):
        return self.jobs.get(key)

    def touch(self, keys):
        now = time.time()
        with self.lock:
            for k in keys:
                if k in self.jobs:
                    self.jobs[k]["wanted"] = now

    def ahead(self, key):
        """같은 줄에서 이 작업보다 먼저 처리될 작업 수 (진행 중 포함)."""
        job = self.jobs.get(key)
        if not job:
            return 0
        with self.lock:
            return sum(1 for j in self.jobs.values() if j["lane"] == job["lane"] and j["seq"] < job["seq"]
                       and j["status"] in ("queued", "running"))

    def _loop(self, q):
        while True:
            key, fn = q.get()
            job = self.jobs.get(key)
            if job is None or job["status"] != "queued":
                continue
            if time.time() - job["wanted"] > STALE_SEC:
                with self.lock:
                    self.jobs.pop(key, None)
                continue

            def progress(done, total, job=job):
                job["done"], job["total"] = done, total

            job["status"] = "running"
            try:
                job["result"] = fn(progress)
                job["status"] = "done"
            except Exception as e:   # 화면에 원인을 보여 주고 다음 작업으로 넘어간다
                job["error"] = f"{type(e).__name__}: {e}"
                job["status"] = "error"
            job["finished"] = time.time()
            self._prune()

    def _prune(self):
        with self.lock:
            for prefix, keep in KEEP.items():
                done = sorted((j["finished"], k) for k, j in self.jobs.items()
                              if k.startswith(prefix + "_") and j["status"] in ("done", "error"))
                for _, k in done[:-keep]:
                    self.jobs.pop(k, None)
