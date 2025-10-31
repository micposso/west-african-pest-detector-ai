import React, { useState } from 'react';
import * as ort from 'onnxruntime-web';
import { Button, Container, Typography, Box, TextField, CircularProgress } from '@mui/material';

const MODEL_URL = '/model.onnx';
const CLASS_NAMES = [
  'bean_bruchid',
  'fall_armyworm',
  'maruca',
  'other',
  'stemborer',
  'whitefly'
];

export default function App() {
  const [image, setImage] = useState(null);
  const [predictions, setPredictions] = useState([]);
  const [loading, setLoading] = useState(false);

  const preprocess = async (img) => {
    const canvas = document.createElement('canvas');
    canvas.width = 224;
    canvas.height = 224;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(img, 0, 0, 224, 224);
    const imageData = ctx.getImageData(0, 0, 224, 224).data;
    const floatArray = new Float32Array(1 * 3 * 224 * 224);
    for (let i = 0; i < 224 * 224; i++) {
      floatArray[i] = imageData[i * 4] / 255;
      floatArray[i + 224 * 224] = imageData[i * 4 + 1] / 255;
      floatArray[i + 2 * 224 * 224] = imageData[i * 4 + 2] / 255;
    }
    return new ort.Tensor('float32', floatArray, [1, 3, 224, 224]);
  };

  const handleUpload = async (e) => {
    const file = e.target.files[0];
    const img = new Image();
    img.src = URL.createObjectURL(file);
    img.onload = async () => {
      setImage(img.src);
      setLoading(true);
      setPredictions([]);
      try {
        const tensor = await preprocess(img);
        const session = await ort.InferenceSession.create(MODEL_URL);
        const feeds = { input: tensor };
        const output = await session.run(feeds);
        const logits = output.logits.data;
        const predictionsWithNames = Array.from(logits)
          .map((prob, index) => ({
            className: CLASS_NAMES[index],
            probability: parseFloat((prob * 100).toFixed(2))
          }))
          .sort((a, b) => b.probability - a.probability);
        setPredictions(predictionsWithNames);
      } catch (error) {
        console.error('Error during inference:', error);
      } finally {
        setLoading(false);
      }
    };
  };

  return (
    <Container>
      <Typography variant="h4" gutterBottom>Pest Classifier</Typography>
      <Button variant="contained" component="label">
        Upload Image
        <input type="file" hidden accept="image/*" onChange={handleUpload} />
      </Button>
      {image && (
        <Box mt={2}>
          <img src={image} alt="Uploaded" style={{ maxWidth: "300px" }} />
        </Box>
      )}
      {loading && (
        <Box mt={2} display="flex" justifyContent="center" alignItems="center">
          <CircularProgress />
          <Typography variant="body1" sx={{ ml: 2 }}>Processing image...</Typography>
        </Box>
      )}
      {predictions.length > 0 && (
        <Box mt={2}>
          <Typography variant="h6">Predictions</Typography>
          {predictions.map((pred, i) => (
            <TextField
              key={i}
              label={pred.className.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase())}
              value={`${pred.probability}%`}
              fullWidth
              margin="dense"
              InputProps={{ readOnly: true }}
            />
          ))}
        </Box>
      )}
    </Container>
  );
}