#!/bin/bash
pkill -f 'watchdo[g].sh'
sleep 2
pkill -f 'train.p[y] --policy'
sleep 5
echo "trainers: $(pgrep -fc 'train.p[y] --policy')  watchdogs: $(pgrep -fc 'watchdo[g].sh')"
