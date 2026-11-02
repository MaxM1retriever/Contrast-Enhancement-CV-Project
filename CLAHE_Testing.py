import cv2
import numpy as np


################ ENHANCE ##################
#contrast limit default=40, default size=8x8
def clahe_enhance(image, clip_limit=40.0, tile_grid_size=(8, 8)):

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB) #convert BGR to LAB
    #grab the light channel separately from the other channels
    light_channel, a_channel, b_channel = cv2.split(lab)

    #plug the parameters into the CLAHE function
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    light_enhanced = clahe.apply(light_channel) #enhance the light channel

    all_enhanced = cv2.merge((light_enhanced, a_channel, b_channel)) #recombine
    enhanced_image = cv2.cvtColor(all_enhanced, cv2.COLOR_LAB2BGR) #convert back to BGR

    return enhanced_image

###########################################


def he_enhance(image):

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB) #convert BGR to LAB
    #grab the light channel separately from the other channels
    light_channel, a_channel, b_channel = cv2.split(lab)


    #apply global histogram equalization to the light channel
    light_enhanced = cv2.equalizeHist(light_channel)

    all_enhanced = cv2.merge((light_enhanced, a_channel, b_channel)) #recombine
    enhanced_image = cv2.cvtColor(all_enhanced, cv2.COLOR_LAB2BGR) #convert back to BGR

    return enhanced_image


############# FACE DETECTION ###############
#face_detector = cv2.FaceDetectorYN -- IN PROGRESS


def face_detection(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)#convert from BGR to grayscale

    #run the face detection model
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    return faces #array of bounding boxes' [(X, Y), width, height]

###########################################



############### FACE MASK #################
def face_mask(image, faces):
    #IN PROGRESS
    pass

###########################################
