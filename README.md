1\. 사전 준비 (Prerequisites)

Docker Desktop 설치

Google AI Studio에서 Gemini API Key 발급



2\. 환경 변수 설정

프로젝트 루트 디렉토리에 .env 파일을 생성하고 API 키를 입력하세요.

\# .env 파일 생성

GEMINI\_API\_KEY=your\_api\_key\_here



3\. Docker로 실행 (권장)

터미널(CMD/PowerShell)을 열고 프로젝트 루트에서 다음 명령어를 실행합니다.



\# 컨테이너 빌드 및 실행

docker-compose up --build

초기 실행 시 OCR 모델 다운로드 등으로 인해 시간이 소요될 수 있습니다.



실행이 완료되면 브라우저에서 http://localhost:8501 로 접속합니다.

