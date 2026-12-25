# Doc-to-Mail

공문 PDF를 제목, 글, 표, 이미지로 나눠서 메일 본문으로 바꾸는 웹 도구입니다.

![공문 PDF와 변환 결과](convert.png)

행정실에서 일할 때 직원분들이 공문을 메일로 옮기시는 걸 보고 졸업논문으로 만들었습니다. 코드 일부는 AI로 작성했습니다.

## 실행

```bash
git clone https://github.com/vionicbest/Office_Automation.git
cd Office_Automation
docker compose up --build
```

1. http://localhost:3000 을 열고 **서식 설정**에서 설정을 하나 저장합니다. 저장된 설정이 없으면 편집 화면이 비어 있습니다.
2. **PDF 업로드**에서 `sample.pdf`를 올립니다. 위 그림에 쓴 예시 공문입니다.
3. 편집 화면에서 고친 뒤 **전체 복사**를 누르고 메일에 붙여 넣습니다.

서식 설정의 앞뒤 글에 `{제목}`을 쓰면 공문 제목으로 바뀝니다.

## 변환 순서

1. 첫 가로선 위에서 제목을 찾고, 넓은 여백이 나올 때까지를 본문으로 자릅니다.
2. 본문을 10px 이상 빈 곳마다 잘게 나눈 다음, 이어진 조각 중 높이가 70px보다 낮은 것끼리 합쳐 글로 봅니다. 여백이 넓은 곳에서 한 번에 자르면 한 문단이 한 줄씩 잘리는 경우가 있었습니다.
3. 나머지 조각에서 서로 만나는 선을 Union-Find로 묶어 표를 찾고, 선의 좌표로 행과 열, 합친 칸을 계산해 HTML 표로 만듭니다.
4. 표가 아니면 이미지로 남깁니다.

## 구조

```
doc-to-mail-backend/      FastAPI
  app/main.py             업로드 API
  app/split_pdf.py        PDF 나누기, 표 복원
doc-to-mail-frontend/     Next.js, TypeScript
  app/settings/           서식 설정
  app/upload/             PDF 업로드
  app/editor/[docId]/     편집, 전체 복사
```

## 한계

- 제목 아래 가로선이 있고 본문 뒤에 넓은 여백이 있는 공문만 변환됩니다.
- 스캔한 PDF는 변환하지 못합니다.
