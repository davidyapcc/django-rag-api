# VPN Basics

## What it does

A VPN sends your traffic through an encrypted tunnel to a server run by the VPN provider. Websites then see the server's address instead of your own. It does not make a slow connection faster.

## Protocols

WireGuard is the fastest common protocol and the simplest to set up. OpenVPN is older and works on almost every device. Avoid PPTP, which has been broken for years.

## DNS leaks

A DNS leak happens when lookups travel outside the tunnel to your internet provider's resolver. Turn on the leak protection setting in the VPN app and test it after every update.

## Running it on the router

Installing the VPN on the router covers every device in the home, including televisions and consoles. Expect lower speeds, because a router's processor is slow at encryption.

## Kill switch

A kill switch blocks all traffic when the tunnel drops, so nothing leaves unprotected. Keep it on when using public Wi-Fi in cafes and airports.
