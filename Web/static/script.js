const rawVideo = document.getElementById('raw-camera');
const hiddenCanvas = document.getElementById('hidden-canvas');
const context = hiddenCanvas.getContext('2d');
const aiVideoDisplay = document.getElementById('ai-video');
const statusText = document.getElementById('status-text');

const ws = new WebSocket("ws://localhost:8000/ws");

// 1. Mở Camera người dùng
navigator.mediaDevices.getUserMedia({ video: true })
    .then(stream => { rawVideo.srcObject = stream; })
    .catch(err => console.error("Lỗi Camera: ", err));

// 2. Gửi ảnh lên Server liên tục
ws.onopen = () => {
    setInterval(() => {
        if (rawVideo.readyState === rawVideo.HAVE_ENOUGH_DATA) {
            hiddenCanvas.width = rawVideo.videoWidth;
            hiddenCanvas.height = rawVideo.videoHeight;
            context.drawImage(rawVideo, 0, 0, hiddenCanvas.width, hiddenCanvas.height);
            
            const imageData = hiddenCanvas.toDataURL('image/jpeg', 0.6); // Chất lượng 60% cho nhẹ
            ws.send(imageData);
        }
    }, 100); // Gửi 10 FPS
};

// 3. Nhận ảnh + Kết quả từ Server trả về
ws.onmessage = (event) => {
    const response = JSON.parse(event.data);
    
    // Cập nhật khung hình đã được vẽ hộp từ AI
    aiVideoDisplay.src = response.image;
    
    // Cập nhật trạng thái bằng chữ
    if (response.status === "NGỦ GẬT!") {
        statusText.className = "alert";
        statusText.innerText = `CẢNH BÁO: TÀI XẾ ĐANG NGỦ GẬT! (Độ tự tin: ${response.score})`;
        // Có thể code thêm âm thanh báo động (Beep) ở đây
    } else {
        statusText.className = "safe";
        statusText.innerText = `Trạng thái: Tỉnh táo (${response.score})`;
    }
};