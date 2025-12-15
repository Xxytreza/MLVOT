# Visual Object Tracking: My Journey Through the TPs

The full video demonstrations are available for download on SwissTransfer due to their large file size. The GIFs shown below are compressed versions for quick viewing. Here is the url: https://www.swisstransfer.com/d/176e7717-02c4-41d3-9100-42994c3b4377 (it expires 14/01 so send me a mail if it is not available anymore)

## TP1:

The first practical session introduced me to the fundamentals of Kalman filtering for tracking a bouncing ball in a video. At first glance, it seemed like a simple task: track a ball moving across the screen.

I started by building the KalmanFilter class with all the necessary matrices: the state transition matrix A, control input matrix B, observation matrix H, and the covariance matrices Q and R. The mathematical theory made sense on paper, but translating it into working code was another story. My first attempts had the predicted box moving in completely wrong directions, which was frustrating to watch. After some debugging, I realized I was initializing the state vector incorrectly. The initial position wasn't being set from the first detection.

What really surprised me was seeing the filter work in real-time. The blue predicted box would anticipate where the ball was going, and the red estimated box provided a smooth, filtered trajectory that was much more stable than the raw detections. The trajectory visualization with the red line following the ball's path was satisfying to watch. I learned that Kalman filters aren't just mathematical abstractions but practical tools that can significantly improve tracking performance even in simple scenarios.

![TP1 Kalman Filter Tracking](2D_Kalman-Filter_TP1/tp1_kalman_tracking.gif)

## TP2:

Moving from single-object to multi-object tracking felt like jumping into the deep end. TP2 introduced me to data association using Intersection over Union (IoU) and the Hungarian algorithm. The challenge here wasn't just tracking objects, but figuring out which detection in the current frame corresponds to which track from the previous frame.

I started by creating a proper class structure with Track objects to maintain state for each tracked object. Each track needed to remember its bounding box, how many frames it had been matched, and how many frames had passed since its last update. Implementing the IoU calculation was straightforward, it's just geometry, but I kept secondguessing myself on whether I had the formula right. Stack Overflow became my friend for double-checking the intersection and union calculations.

The real problem was the data association. I built a similarity matrix where each element represented the IoU between a track and a detection. Then I had to convert this to a cost matrix for the Hungarian algorithm because scipy's linear_sum_assignment minimizes cost. This was a simple transformation (cost = 1 - IoU), but I initially forgot to do it and spent way too long wondering why my tracks were being assigned to the worst possible detections.

The Hungarian algorithm itself was really good. I just called the function and it gave me optimal assignments. But then came the filtering. Not every assignment was valid; some tracks and detections had very low IoU, meaning they probably weren't actually the same object. I set a threshold of 0.3 and only accepted matches above that value. Figuring out which detections and tracks were unmatched required careful bookkeeping, and I made several mistakes with index management before getting it right.

The tracker worked well for the most part, but it had a significant problem when people crossed paths. When two people got close to each other or one passed in front of another, the tracker would lose track and sometimes swap their IDs. This was frustrating because the IoU-based matching couldn't distinguish between them when they got too close. The bounding boxes also jittered a lot because I was directly using the detection coordinates without any smoothing. Still, for scenes where people maintained some distance, it was working reasonably well.

![TP2 IoU Tracking](IOU_Tracking_TP2/results/ADL-Rundle-6_Yolov5s_tracking.gif)

## TP3:

This is where things got really fun. I needed to merge everything I'd learned, giving each tracked person their own Kalman filter to predict where they'd be next. On paper, it sounded straightforward: just add a Kalman filter to each track, but the implementation turned out to be way more nuanced than I expected.

The first challenge was modifying the Track class to include a Kalman filter. I had to convert between bounding box format ([x, y, width, height]) and the centroid representation that the Kalman filter used. The conversion functions seemed simple, but I had to be careful about whether I was predicting the next position or updating with a measurement. I also added smoothing for the bounding box size using an exponential moving average, which helped reduce the jittery appearance.

The logic flow for each frame became more complex. I needed to: mark all tracks as missed initially, predict their positions using Kalman filters, compute the IoU matrix using the predicted positions (not the last known positions), associate detections to tracks using the Hungarian algorithm, update matched tracks with both the detection and the Kalman filter, handle unmatched detections by creating new tracks, and decide when to display predicted boxes for tracks that lost their detections.

One tricky part was understanding when to show predictions. I couldn't just show a prediction for every track that missed a detection, because that would fill the screen with boxes for objects that had left the scene. The reference implementation had a MIN_OBSERVED_FRAME threshold where tracks needed to have a certain number of successful matches before they were trusted enough to show predictions. I set this to 30 frames, which meant new tracks had to prove themselves before their predictions were displayed.

I also ran into issues with "phantom tracks", which are tracks that would like track only where the person was and not really where he was.

Honestly, TP3 is where I struggled the most. I couldn't get really good results despite all my efforts. The ghost tracking was a persistent problem that I couldn't fully solve. Even worse, when someone passed in front of the shopping storefront in the video, their reflection in the glass would get tracked as a separate person. This caused all sorts of ID switching issues because the tracker would sometimes lock onto the reflection instead of the actual person. The trajectories were smoother than TP2, yes, but the tracking reliability was disappointing. I kept tweaking parameters but couldn't get it to work as well as I hoped.

![TP3 Kalman IoU Tracking](Kalman_IoU_Tracking_TP3/results/ADL-Rundle-6_Yolov5s_kalman_tracking.gif)

## TP4:

The final TP was where things got more sophisticated. I had to incorporate a deep learning model that could extract features about people's appearance. The idea was that instead of just relying on box overlap, the tracker could also consider appearance. If two people are wearing similar clothing, they might be the same person even if they're separated by some distance.

I had to integrate an ONNX model (OSNet trained on Market1501) that could extract 512-dimensional feature vectors from image patches. The feature extraction pipeline required careful preprocessing: resizing patches to 64x128, converting BGR to RGB, normalizing with ImageNet statistics, and transposing to CHW format. I initially made a mistake in the normalization. I was dividing by 255 first and then normalizing, when I should have been applying the mean/std directly to the pixel values. This caused the features to be completely wrong until I corrected it.

The combined similarity computation was the heart of the system. I created a cost matrix that was a weighted combination of IoU cost and appearance cost: `Cost = α * (1-IoU) + β * (1-CosineSim)`. Initially, I tried computing similarity as `α * IoU + β * Similarity` and converting to cost afterward, but the reference implementation showed me it was cleaner to compute costs directly. I used α=0.7 for IoU and β=0.3 for appearance, favoring spatial proximity over visual similarity.

Performance was a major concern. My first implementation extracted features for every track-detection pair, which was incredibly slow. I quickly realized I should extract features for all detections once at the beginning of each frame, then compute the similarity matrix efficiently. This batched approach made the tracker run much faster, though it was still slower than the pure IoU+Kalman version from TP3.

The improvement in tracking quality was significant. TP4 worked really, really well. The tracker handled ID switches much better when people crossed paths because it could distinguish between them based on appearance. The reflection problem from TP3 was greatly reduced because the appearance features could tell that the reflection didn't match the person's actual appearance from other angles. Objects that moved quickly between frames were correctly matched, and the feature vectors helped maintain identity during longer occlusions. Even when people wore similar clothing, the tracker did a much better job than the previous versions. This felt like a proper, reliable tracking system.

![TP4 ReID Tracking](ReID_Tracking_TP4/results/ADL-Rundle-6_Yolov5s_reid_tracking.gif)

## Conclusion

I went from barely understanding what a Kalman filter was to building a complete multi-object tracker that uses deep learning for appearance matching. I know that my code is far from perfect. There are probably still edge cases in there, and I'm sure the performance could be better. But it works, and more importantly, I understand why it works.

The most valuable lesson I learned is that complex systems are really just simple ideas stacked on top of each other. Tracking is fundamentally about three things: predict where the object will be, figure out which detections match which predictions, and update. Whether you're tracking one ball or fifty people, whether you're using simple box overlap or fancy neural network features, that basic cycle is always the same.
