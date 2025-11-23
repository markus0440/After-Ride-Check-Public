# After Ride Check Telegram Bot

> A Telegram bot that helps collect **4 distinct car angles** after a ride using **YOLO + angle encoder + car classifier**, and guides the user through the process directly in Telegram.

<p align="center">
  <img src="docs/demo.gif" alt="Demo: After Ride Check Bot" width="300">
</p>

---
## Quick Start (Docker Compose)

### 0) Telegram Bot setup

1. Create a bot via **@BotFather** and get the `API_TOKEN`.

### 1) Prepare the repository

1. Place the project in a path **without Cyrillic characters** (this avoids random tooling issues).

2. Rename `.envexample` to `.env`

### 2) Configure `.env`

Open `.env` and fill in your `API_TOKEN`:

`API_TOKEN=1234567890:AAH-ExampleTokenFromBotFather`

### 3) Launch the stack

From the project root

`docker compose up -d --build`

Check logs:

`docker compose logs -f ydrive_bot`

If everything is fine, you’ll see something like:

`Бот запущен. Ожидаю фото...`

Now open Telegram and talk to your bot.

---

## How the bot works

### 1) Start a session

- In Telegram, press **🚀 Новая сессия** or send **/new**.  
- The bot creates a session with:
  - **4 required distinct angles**  
  - **Minimum angular gap:** `MIN_GAP_DEG` (default **25°**)

---

### 2) Send photos

Send a **photo of a car** (the bot only accepts photos).

For each photo the bot:

1. **Detects the car**  
   Runs YOLO (`yolov8s.pt`), finds the bounding box, and crops the image  
   *(via `do_letterbox.py`)*.

2. **Estimates the view angle**  
   Passes the crop into **AngleInferencePipeline**  
   *(from `angle_infer.py`)*.

3. **Predicts top-3 car classes**  
   Uses **ResnetModelClassifier**  
   *(from `model_classifier.py`)*.

4. **Checks angle uniqueness**  
   Uses **SessionAngleGuard** to compare with previously accepted shots.

---

### 3) If the angle is too similar

The bot responds with a cropped image and a message:

> 🔁 Похожий ракурс: **XX.X°**.  
> Минимальная разница до уже принятых: **YY.Y°**.  
> Автомобиль: car_model*  
> Нужно ≥ **25°**. Попробуй изменить ракурс.

---

### 4) If the angle is accepted

The bot adds the angle to the session and replies:

> ✅ Принято **#N**: **XX.X°** (minΔ = **YY.Y°**)  
> Автомобиль: car_model*  
> Осталось снимков: **K**

---

### 5) Automatic completion

When the session reaches **4 accepted angles**:

- The bot prints a summary:

  > 🎉 Сессия завершена: получены **4 разных ракурса**  
  > #1: …  
  > #2: …

- Sends **all accepted crops** as a **single media group** with captions.
- Clears the session.
- Suggests starting a new one.

---

### 6) Manual completion

Press **❌ Завершить** or send **/cancel**:

- If there are accepted angles → the bot sends a summary + the crops.
- If no session exists → the bot notifies the user and shows the menu.

---

### 7) Other messages

Any non-photo message triggers:

> ℹ️ Принимаю только фотографии.  
> Для старта нажми «🚀 Новая сессия».

---
## Common operations

- **View logs**
    
    `docker compose logs -f ydrive_bot`
    
- **Restart the bot container**
    
    `docker compose restart ydrive_bot`
    
- **Stop everything**
    
    `docker compose down`
    

---

## Project structure

```
├── main_bot.py               # Telegram bot, session logic, orchestration
├── do_letterbox.py           # YOLO-based car detection & cropping
├── angle_infer.py            # angle encoder pipeline
├── model_classifier.py       # car classifier (ResNet-based)
├── checkpoints/              # model weights
├── tg_tmp/                   # temp crops for Telegram responses
├── train_loop/               # notebooks for training / experiments
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env / .envexample
```

