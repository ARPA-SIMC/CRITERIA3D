#-----------------------------------------------------
#
#   crop library
#   This project is part of CRITERIA-3D distribution
#
#-----------------------------------------------------

QT   -= core gui

TARGET = crop
TEMPLATE = lib
CONFIG += staticlib
CONFIG += c++17

CONFIG += debug_and_release

unix:{
    CONFIG(debug, debug|release) {
        TARGET = debug/crop
    } else {
        TARGET = release/crop
    }
}
win32:{
    TARGET = crop
}

INCLUDEPATH +=  ../crit3dDate ../mathFunctions ../soil

SOURCES += crop.cpp \
    rainfallInterception.cpp \
    root.cpp \
    development.cpp \
    biomass.cpp

HEADERS += crop.h \
    biomass.h \
    landUnit.h \
    rainfallInterception.h \
    root.h \
    development.h


