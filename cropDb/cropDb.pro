#-----------------------------------------------------
#
#   crop library
#   This project is part of CRITERIA-3D distribution
#
#-----------------------------------------------------

QT -= gui
QT += sql

TARGET = cropDb
TEMPLATE = lib
CONFIG += staticlib
CONFIG += c++17

CONFIG += debug_and_release

unix:{
    CONFIG(debug, debug|release) {
        TARGET = debug/cropDb
    } else {
        TARGET = release/cropDb
    }
}
win32:{
    TARGET = cropDb
}

INCLUDEPATH +=  ../crit3dDate ../mathFunctions ../soil ../crop ../utilities

SOURCES += \
    cropDbQuery.cpp \
    cropDbTools.cpp 

HEADERS += \
    cropDbQuery.h \
    cropDbTools.h 


