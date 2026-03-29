import React, { useEffect, useRef, useState } from 'react';
import { FaceLandmarker, HandLandmarker, FilesetResolver, NormalizedLandmark } from '@mediapipe/tasks-vision';

const GRID_COLS = 40;
const GRID_ROWS = 30;
const CHARS = "五官碎片与字符的拼贴轻微移动明显晃动静止不动假脸网格揭露程度".split('');
const EMOJIS = ['😂', '😍', '😭', '😡', '😱', '🤡', '👽', '👻', '💩', '💀'];

interface EmojiParticle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  emoji: string;
  size: number;
  state: 'scatter' | 'stick' | 'fall';
  targetType: 'face' | 'shoulderL' | 'shoulderR' | 'head';
  targetIndex: number;
  offsetX: number;
  offsetY: number;
  rotation: number;
  vRot: number;
}

// Easing function for smooth pop-in
const easeOutBack = (x: number): number => {
  const c1 = 1.70158;
  const c3 = c1 + 1;
  return 1 + c3 * Math.pow(x - 1, 3) + c1 * Math.pow(x - 1, 2);
};

const emojiCache: Record<string, HTMLCanvasElement> = {};
const getEmojiCanvas = (emoji: string) => {
  if (emojiCache[emoji]) return emojiCache[emoji];
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d');
  if (ctx) {
    ctx.font = '48px sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(emoji, 32, 32);
  }
  emojiCache[emoji] = c;
  return c;
};

const charCache: Record<string, HTMLCanvasElement> = {};
const getCharCanvas = (char: string, w: number, h: number) => {
  const key = `${char}_${Math.round(w)}_${Math.round(h)}`;
  if (charCache[key]) return charCache[key];
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d');
  if (ctx) {
    ctx.fillStyle = 'white';
    ctx.font = `${h * 0.7}px monospace`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(char, w / 2, h / 2);
  }
  charCache[key] = c;
  return c;
};

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [status, setStatus] = useState('Loading AI Models...');
  const [showRetry, setShowRetry] = useState(false);

  const faceLandmarkerRef = useRef<FaceLandmarker | null>(null);
  const handLandmarkerRef = useRef<HandLandmarker | null>(null);
  const requestRef = useRef<number>(0);
  const lastVideoTimeRef = useRef<number>(-1);
  
  const stateRef = useRef({
    activity: 0,
    reveal: 0,
    density: 0.3,
    stillTime: 0,
    lastNosePos: { x: 0, y: 0 },
    fragments: [] as { type: string, x: number, y: number, w: number, h: number }[],
    
    // New Effect States
    effectState: 0, // 0: Normal, 1: Pages, 2: Glitch, 3: Emojis
    handOpenStartTime: 0,
    glitchStartTime: 0,
    particles: [] as EmojiParticle[],
    lastHandPos: { x: 0, y: 0 },
    shakeAmount: 0,
    lastHandOpenTime: 0,
    handHasClosedSinceLastTrigger: true,
    handStillStartTime: 0,
  });

  useEffect(() => {
    let active = true;
    const init = async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
        );
        const faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`,
            delegate: "GPU"
          },
          outputFaceBlendshapes: false,
          runningMode: "VIDEO",
          numFaces: 1
        });
        const handLandmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
            delegate: "GPU"
          },
          runningMode: "VIDEO",
          numHands: 2
        });
        if (!active) return;
        faceLandmarkerRef.current = faceLandmarker;
        handLandmarkerRef.current = handLandmarker;
        setStatus('Requesting Camera...');
        setShowRetry(false);
        startCamera();
      } catch (err) {
        console.error(err);
        setStatus('Error loading models. Please refresh.');
        setShowRetry(true);
      }
    };
    init();
    return () => { active = false; cancelAnimationFrame(requestRef.current); };
  }, []);

  const startCamera = async () => {
    try {
      setShowRetry(false);
      setStatus('Requesting Camera...');
      const stream = await navigator.mediaDevices.getUserMedia({ 
        video: { width: 1280, height: 720, facingMode: 'user' } 
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.onloadedmetadata = () => {
          videoRef.current?.play();
          setStatus('');
          requestRef.current = requestAnimationFrame(renderLoop);
        };
      }
    } catch (err) {
      console.error("Camera error:", err);
      setStatus('Camera access denied or unavailable. Please allow camera access in your browser settings.');
      setShowRetry(true);
    }
  };

  const extractFragments = (landmarks: NormalizedLandmark[], videoW: number, videoH: number) => {
    const getBBox = (indices: number[], padding = 0.5) => {
      let minX = 1, minY = 1, maxX = 0, maxY = 0;
      indices.forEach(i => {
        const lm = landmarks[i];
        if (lm.x < minX) minX = lm.x;
        if (lm.x > maxX) maxX = lm.x;
        if (lm.y < minY) minY = lm.y;
        if (lm.y > maxY) maxY = lm.y;
      });
      const padX = (maxX - minX) * padding;
      const padY = (maxY - minY) * padding;
      return {
        x: Math.max(0, (minX - padX) * videoW),
        y: Math.max(0, (minY - padY) * videoH),
        w: Math.min(videoW, (maxX - minX + padX * 2) * videoW),
        h: Math.min(videoH, (maxY - minY + padY * 2) * videoH)
      };
    };

    return [
      { type: 'eyeL', ...getBBox([33, 133, 159, 145]) },
      { type: 'eyeR', ...getBBox([362, 263, 386, 374]) },
      { type: 'nose', ...getBBox([1, 2, 4, 5, 195]) },
      { type: 'mouth', ...getBBox([0, 17, 61, 291]) }
    ];
  };

  const isHandOpen = (landmarks: NormalizedLandmark[]) => {
    const dist = (p1: NormalizedLandmark, p2: NormalizedLandmark) => Math.hypot(p1.x - p2.x, p1.y - p2.y);
    const wrist = landmarks[0];
    const fingersOpen = [
      dist(landmarks[8], wrist) > dist(landmarks[6], wrist),
      dist(landmarks[12], wrist) > dist(landmarks[10], wrist),
      dist(landmarks[16], wrist) > dist(landmarks[14], wrist),
      dist(landmarks[20], wrist) > dist(landmarks[18], wrist),
    ];
    
    const palmCenter = {
       x: (landmarks[0].x + landmarks[5].x + landmarks[17].x) / 3,
       y: (landmarks[0].y + landmarks[5].y + landmarks[17].y) / 3
    };
    const thumbOpen = dist(landmarks[4], palmCenter) > dist(landmarks[2], palmCenter);
    
    return fingersOpen.filter(Boolean).length + (thumbOpen ? 1 : 0) >= 4;
  };

  const drawInsPage = (ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, emoji: string, glitch: boolean, glitchIntensity: number) => {
    ctx.save();
    
    let drawX = x;
    let drawY = y;

    if (glitch) {
      drawX += (Math.random() - 0.5) * 10 * glitchIntensity;
      drawY += (Math.random() - 0.5) * 10 * glitchIntensity;
      
      // RGB split effect
      if (Math.random() < glitchIntensity * 0.5) {
        ctx.fillStyle = 'rgba(255,0,0,0.5)';
        ctx.fillRect(drawX - 3, drawY, w, h);
        ctx.fillStyle = 'rgba(0,255,255,0.5)';
        ctx.fillRect(drawX + 3, drawY, w, h);
      }
    }
    
    // Main Card Background
    ctx.fillStyle = '#ffffff';
    ctx.shadowColor = 'rgba(0,0,0,0.1)';
    ctx.shadowBlur = 15;
    ctx.shadowOffsetY = 5;
    ctx.beginPath();
    ctx.roundRect(drawX, drawY, w, h, 8);
    ctx.fill();
    ctx.shadowColor = 'transparent';
    
    // Header
    const headerH = 40;
    ctx.beginPath();
    ctx.arc(drawX + 20, drawY + headerH / 2, 12, 0, Math.PI * 2);
    ctx.fillStyle = '#e1e1e1';
    ctx.fill();
    
    // Username placeholder
    ctx.fillStyle = '#262626';
    ctx.font = 'bold 12px sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText('user_name', drawX + 40, drawY + headerH / 2);
    
    // More options dots
    ctx.fillText('•••', drawX + w - 20, drawY + headerH / 2);
    
    // Image area
    const imgSize = w;
    ctx.fillStyle = '#fafafa';
    ctx.fillRect(drawX, drawY + headerH, imgSize, imgSize);
    
    // Emoji
    ctx.fillStyle = '#000';
    ctx.font = `${imgSize * 0.5}px sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    if (glitch && Math.random() < glitchIntensity * 0.3) {
      ctx.fillText('⚠️', drawX + imgSize/2, drawY + headerH + imgSize/2);
    } else {
      ctx.fillText(emoji, drawX + imgSize/2, drawY + headerH + imgSize/2);
    }
    
    // Action bar (Like, Comment, Share)
    const actionY = drawY + headerH + imgSize + 15;
    ctx.fillStyle = '#262626';
    ctx.font = '16px sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText('♡ 💬 ↗', drawX + 10, actionY);
    ctx.textAlign = 'right';
    ctx.fillText('⚑', drawX + w - 10, actionY);
    
    // Likes and Caption
    ctx.fillStyle = '#262626';
    ctx.font = 'bold 11px sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText('1,024 likes', drawX + 10, actionY + 20);
    
    ctx.font = '11px sans-serif';
    ctx.fillText('user_name', drawX + 10, actionY + 36);
    ctx.fillStyle = '#8e8e8e';
    ctx.fillText(' View all 42 comments', drawX + 10, actionY + 52);
    
    ctx.restore();
  };

  const drawErrorDialog = (ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number) => {
    ctx.save();
    ctx.fillStyle = '#ece9d8';
    ctx.shadowColor = 'rgba(0,0,0,0.5)';
    ctx.shadowBlur = 10;
    ctx.shadowOffsetY = 5;
    ctx.fillRect(x, y, w, h);
    ctx.shadowColor = 'transparent';
    
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x, y + h); ctx.lineTo(x, y); ctx.lineTo(x + w, y);
    ctx.stroke();
    ctx.strokeStyle = '#aca899';
    ctx.beginPath();
    ctx.moveTo(x, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y);
    ctx.stroke();
    
    // Title bar
    ctx.fillStyle = '#0055ea';
    ctx.fillRect(x + 3, y + 3, w - 6, 22);
    ctx.fillStyle = '#fff';
    ctx.font = 'bold 12px Tahoma, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('System Error', x + 8, y + 7);
    
    // Close button
    ctx.fillStyle = '#d4d0c8';
    ctx.fillRect(x + w - 21, y + 5, 16, 14);
    ctx.fillStyle = '#000';
    ctx.font = '10px Tahoma';
    ctx.fillText('X', x + w - 17, y + 7);
    
    // Content
    ctx.fillStyle = '#000';
    ctx.font = '13px Tahoma, sans-serif';
    ctx.fillText('A fatal exception 0E has occurred at', x + 15, y + 45);
    ctx.fillText('0028:C0011E36 in VXD VMM(01).', x + 15, y + 65);
    ctx.restore();
  };

  const renderLoop = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const faceLandmarker = faceLandmarkerRef.current;
    const handLandmarker = handLandmarkerRef.current;
    const state = stateRef.current;

    if (!video || !canvas || !faceLandmarker || !handLandmarker || video.readyState < 2) {
      requestRef.current = requestAnimationFrame(renderLoop);
      return;
    }

    if (canvas.width !== video.videoWidth) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    
    const now = performance.now();

    let faceLandmarks: NormalizedLandmark[] | null = null;
    let handLandmarks: NormalizedLandmark[][] = [];
    
    if (video.currentTime !== lastVideoTimeRef.current) {
      lastVideoTimeRef.current = video.currentTime;
      const faceResult = faceLandmarker.detectForVideo(video, now);
      if (faceResult.faceLandmarks && faceResult.faceLandmarks.length > 0) {
        faceLandmarks = faceResult.faceLandmarks[0];
      }
      const handResult = handLandmarker.detectForVideo(video, now);
      if (handResult.landmarks) {
        handLandmarks = handResult.landmarks;
      }
    }

    // Process Movement & Shake
    let currentActivity = 0;
    if (faceLandmarks) {
      const nose = faceLandmarks[1];
      const dx = nose.x - state.lastNosePos.x;
      const dy = nose.y - state.lastNosePos.y;
      const movement = Math.sqrt(dx * dx + dy * dy);
      
      const upperLip = faceLandmarks[13];
      const lowerLip = faceLandmarks[14];
      const mouthOpen = Math.abs(upperLip.y - lowerLip.y);

      currentActivity = Math.min(1, movement * 30 + mouthOpen * 10);
      state.lastNosePos = { x: nose.x, y: nose.y };

      if (Math.random() < 0.2) {
        state.fragments = extractFragments(faceLandmarks, canvas.width, canvas.height);
      }
    }
    
    let handMovement = 0;
    if (handLandmarks.length > 0) {
      const wrist = handLandmarks[0][0];
      const dx = wrist.x - state.lastHandPos.x;
      const dy = wrist.y - state.lastHandPos.y;
      handMovement = Math.sqrt(dx * dx + dy * dy);
      state.lastHandPos = { x: wrist.x, y: wrist.y };
    }

    state.activity = state.activity * 0.8 + currentActivity * 0.2;
    state.shakeAmount = state.shakeAmount * 0.9 + (currentActivity + handMovement * 20) * 0.1;

    // State Machine Transitions
    let isAnyHandCurrentlyOpen = false;
    for (const hand of handLandmarks) {
      if (isHandOpen(hand)) {
        isAnyHandCurrentlyOpen = true;
        break;
      }
    }

    if (isAnyHandCurrentlyOpen) {
      state.lastHandOpenTime = now;
    }

    // Buffer: consider hand open if it was detected open within the last 500ms
    const isHandOpenBuffered = (now - state.lastHandOpenTime) < 500;

    if (!isHandOpenBuffered) {
      state.handHasClosedSinceLastTrigger = true;
    }

    if (state.effectState === 0) {
      if (isHandOpenBuffered && state.handHasClosedSinceLastTrigger) {
        state.effectState = 1;
        state.handOpenStartTime = now;
        state.handStillStartTime = now;
        state.handHasClosedSinceLastTrigger = false;
      }
    } else if (state.effectState === 1) {
      if (!isHandOpenBuffered) {
        state.effectState = 0; // Cancel if hand closed early
      } else {
        // Reset the stillness timer if the hand moves significantly
        if (handMovement > 0.005) {
          state.handStillStartTime = now;
        }
        
        // Only glitch if the hand has been perfectly still for 4 seconds
        if (now - state.handStillStartTime > 4000) {
          state.effectState = 2;
          state.glitchStartTime = now;
        }
      }
    } else if (state.effectState === 2) {
      if (!isHandOpenBuffered) {
        state.effectState = 0; // Cancel glitch if hand closed
      } else if (now - state.glitchStartTime > 5000) {
        state.effectState = 3;
        // Generate particles
        state.particles = [];
        for (let i = 0; i < 150; i++) {
          const angle = Math.random() * Math.PI * 2;
          const speed = 10 + Math.random() * 20;
          state.particles.push({
            x: canvas.width / 2 + (Math.random() - 0.5) * 200,
            y: canvas.height / 2 + (Math.random() - 0.5) * 200,
            vx: Math.cos(angle) * speed,
            vy: Math.sin(angle) * speed,
            emoji: EMOJIS[Math.floor(Math.random() * EMOJIS.length)],
            size: 15 + Math.random() * 25,
            state: 'scatter',
            targetType: Math.random() > 0.7 ? 'shoulderL' : Math.random() > 0.4 ? 'shoulderR' : Math.random() > 0.5 ? 'head' : 'face',
            targetIndex: Math.floor(Math.random() * 468), // Random face mesh index
            offsetX: (Math.random() - 0.5) * 80,
            offsetY: (Math.random() - 0.5) * 80,
            rotation: Math.random() * Math.PI * 2,
            vRot: (Math.random() - 0.5) * 0.2
          });
        }
      }
    } else if (state.effectState === 3) {
      // If shaken violently, bounce emojis off
      if (state.shakeAmount > 0.4) {
        state.particles.forEach(p => {
          if (p.state === 'stick') {
            p.state = 'fall';
            p.vx = (Math.random() - 0.5) * 40;
            p.vy = -(10 + Math.random() * 20);
            p.vRot = (Math.random() - 0.5) * 0.5;
          }
        });
      }
      
      // If all particles fallen off screen, reset
      if (state.particles.every(p => p.y > canvas.height + 100)) {
        state.effectState = 0;
      }
    }

    // --- Rendering ---
    ctx.fillStyle = 'black';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    if (state.effectState === 0) {
      // Normal Facial Fragment Mirror
      if (state.activity > 0.1) state.stillTime = 0;
      else state.stillTime += 1;

      let targetReveal = 0;
      let targetDensity = 0.3;
      let formFakeFace = false;

      if (state.activity > 0.3) {
        targetReveal = 1.0; targetDensity = 0.5;
      } else if (state.activity > 0.05) {
        targetReveal = 0.0; targetDensity = 0.8; 
      } else {
        targetReveal = 0.0;
        if (state.stillTime > 30) {
          targetDensity = Math.min(1.0, 0.5 + (state.stillTime - 30) * 0.01);
          if (state.stillTime > 90) formFakeFace = true;
        } else {
          targetDensity = 0.5;
        }
      }

      state.reveal = state.reveal * 0.8 + targetReveal * 0.2;
      state.density = state.density * 0.9 + targetDensity * 0.1;

      const cellW = canvas.width / GRID_COLS;
      const cellH = canvas.height / GRID_ROWS;

      for (let r = 0; r < GRID_ROWS; r++) {
        for (let c = 0; c < GRID_COLS; c++) {
          const x = c * cellW;
          const y = r * cellH;

          if (Math.random() < state.reveal) {
            ctx.drawImage(video, x, y, cellW, cellH, x, y, cellW, cellH);
          } else {
            if (Math.random() < state.density && state.fragments.length > 0) {
              let fragToDraw = state.fragments[Math.floor(Math.random() * state.fragments.length)];
              
              if (formFakeFace && faceLandmarks) {
                const cellCX = x + cellW/2;
                const cellCY = y + cellH/2;
                let minDist = Infinity;
                let bestFrag = fragToDraw;
                for (const frag of state.fragments) {
                  const fragCX = frag.x + frag.w/2;
                  const fragCY = frag.y + frag.h/2;
                  const dist = Math.hypot(cellCX - fragCX, cellCY - fragCY);
                  if (dist < minDist) { minDist = dist; bestFrag = frag; }
                }
                if (minDist < canvas.width * 0.25) fragToDraw = bestFrag;
              }

              ctx.save();
              ctx.beginPath(); ctx.rect(x, y, cellW, cellH); ctx.clip();
              if (fragToDraw.w > 0 && fragToDraw.h > 0) {
                try {
                  const scale = 1.2;
                  const dw = cellW * scale; const dh = cellH * scale;
                  const dx = x - (dw - cellW) / 2; const dy = y - (dh - cellH) / 2;
                  ctx.drawImage(video, fragToDraw.x, fragToDraw.y, fragToDraw.w, fragToDraw.h, dx, dy, dw, dh);
                } catch(e) {}
              }
              ctx.strokeStyle = `rgba(255,255,255,${0.05 + state.density * 0.1})`;
              ctx.lineWidth = 1;
              ctx.strokeRect(x, y, cellW, cellH);
              ctx.restore();
            } else {
              const char = CHARS[Math.floor(Math.random() * CHARS.length)];
              const charImg = getCharCanvas(char, cellW, cellH);
              ctx.globalAlpha = 0.2 + state.density * 0.4;
              ctx.drawImage(charImg, x, y);
              ctx.globalAlpha = 1.0;
            }
          }
        }
      }
    } else if (state.effectState === 1 || state.effectState === 2) {
      // Draw background (faded camera)
      ctx.globalAlpha = 0.4;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      ctx.globalAlpha = 1.0;

      const isGlitch = state.effectState === 2;
      const cx = canvas.width / 2;
      const cy = canvas.height / 2;
      
      // Smaller, better proportioned pages
      const pageW = 160;
      const pageH = 260;

      // 5 Pages arranged in a cross/star pattern
      const positions = [
        { x: cx - pageW/2, y: cy - pageH/2 }, // Center
        { x: cx - pageW*1.8, y: cy - pageH*1.1 }, // Top Left
        { x: cx + pageW*0.8, y: cy - pageH*1.1 }, // Top Right
        { x: cx - pageW*1.8, y: cy + pageH*0.1 }, // Bottom Left
        { x: cx + pageW*0.8, y: cy + pageH*0.1 }, // Bottom Right
      ];

      // Intro animation for state 1
      let scale = 1;
      let opacity = 1;
      if (state.effectState === 1) {
        const elapsed = now - state.handOpenStartTime;
        const progress = Math.min(1, elapsed / 800);
        scale = easeOutBack(progress);
        opacity = Math.min(1, elapsed / 300);
      }

      let glitchIntensity = 0;
      if (isGlitch) {
        const elapsedGlitch = now - state.glitchStartTime;
        // Intensity increases over the 5 seconds
        glitchIntensity = Math.min(1, elapsedGlitch / 5000);
      }

      ctx.globalAlpha = opacity;
      positions.forEach((pos, i) => {
        ctx.save();
        // Add slight rotation for a more dynamic feel
        const rot = (i - 2) * 0.05;
        ctx.translate(pos.x + pageW/2, pos.y + pageH/2);
        ctx.rotate(rot);
        ctx.scale(scale, scale);
        ctx.translate(-(pos.x + pageW/2), -(pos.y + pageH/2));
        
        drawInsPage(ctx, pos.x, pos.y, pageW, pageH, EMOJIS[i % EMOJIS.length], isGlitch, glitchIntensity);
        ctx.restore();
      });
      ctx.globalAlpha = 1.0;

      if (isGlitch) {
        // Draw random error dialogs, increasing with intensity
        const numErrors = Math.floor(glitchIntensity * 10);
        for (let i = 0; i < numErrors; i++) {
          if (Math.random() > 0.5) {
            drawErrorDialog(ctx, Math.random() * canvas.width * 0.8, Math.random() * canvas.height * 0.8, 280, 110);
          }
        }
        
        // Glitch lines
        if (Math.random() < glitchIntensity) {
          ctx.fillStyle = 'rgba(255, 255, 255, 0.7)';
          for (let i = 0; i < 5 + glitchIntensity * 15; i++) {
            ctx.fillRect(0, Math.random() * canvas.height, canvas.width, Math.random() * 8);
          }
        }
      }
    } else if (state.effectState === 3) {
      // Draw background (faded camera)
      ctx.globalAlpha = 0.6;
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      ctx.globalAlpha = 1.0;

      // Update and draw particles
      state.particles.forEach(p => {
        if (p.state === 'scatter') {
          p.x += p.vx;
          p.y += p.vy;
          p.vx *= 0.92; // More friction
          p.vy *= 0.92;
          p.rotation += p.vRot;
          
          if (Math.abs(p.vx) < 0.5 && Math.abs(p.vy) < 0.5) {
            p.state = 'stick';
          }
        } else if (p.state === 'stick') {
          if (faceLandmarks) {
            let targetX = canvas.width / 2;
            let targetY = canvas.height / 2;
            
            if (p.targetType === 'face' || p.targetType === 'head') {
              const lm = faceLandmarks[p.targetIndex];
              targetX = lm.x * canvas.width;
              targetY = lm.y * canvas.height;
              if (p.targetType === 'head') targetY -= 120; // Offset for head
            } else if (p.targetType === 'shoulderL') {
              const chin = faceLandmarks[152];
              targetX = chin.x * canvas.width - 180;
              targetY = chin.y * canvas.height + 150;
            } else if (p.targetType === 'shoulderR') {
              const chin = faceLandmarks[152];
              targetX = chin.x * canvas.width + 180;
              targetY = chin.y * canvas.height + 150;
            }

            targetX += p.offsetX;
            targetY += p.offsetY;

            // Smooth interpolation to target
            p.x += (targetX - p.x) * 0.15;
            p.y += (targetY - p.y) * 0.15;
            
            // Slowly align rotation when sticking
            p.rotation *= 0.9;
          }
        } else if (p.state === 'fall') {
          p.vy += 0.8; // Gravity
          p.x += p.vx;
          p.y += p.vy;
          p.rotation += p.vRot;
        }

        const img = getEmojiCanvas(p.emoji);
        const scale = p.size / 48;
        const drawSize = 64 * scale;

        ctx.translate(p.x, p.y);
        ctx.rotate(p.rotation);
        ctx.drawImage(img, -drawSize/2, -drawSize/2, drawSize, drawSize);
        ctx.resetTransform();
      });
    }

    requestRef.current = requestAnimationFrame(renderLoop);
  };

  return (
    <div className="relative w-full h-screen bg-black overflow-hidden flex items-center justify-center font-mono">
      {status && (
        <div className="absolute z-10 flex flex-col items-center gap-4">
          <div className="text-white/80 text-xl tracking-widest animate-pulse bg-black/50 px-6 py-3 rounded-full backdrop-blur-sm text-center max-w-md">
            {status}
          </div>
          {showRetry && (
            <button 
              onClick={startCamera}
              className="px-6 py-2 bg-white/10 hover:bg-white/20 text-white rounded-full backdrop-blur-md transition-colors border border-white/20"
            >
              Retry Camera Access
            </button>
          )}
        </div>
      )}
      <video 
        ref={videoRef} 
        className="hidden" 
        playsInline 
        muted 
      />
      <canvas 
        ref={canvasRef} 
        className="w-full h-full object-cover opacity-90"
        style={{ transform: 'scaleX(-1)' }}
      />
      
      <div className="absolute inset-0 pointer-events-none" 
           style={{ background: 'radial-gradient(circle, transparent 40%, rgba(0,0,0,0.8) 100%)' }} />
    </div>
  );
}
