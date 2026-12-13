import difflib
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote_plus

import requests
from bs4 import BeautifulSoup

from config import Config

logger = logging.getLogger("daz.telegram_layer2")

DOCS_SEARCH_URL = "https://docs-bot-ycm4.onrender.com/api/search?format=html&limit=100&q="
CORE_DOCS_URL = "https://core.telegram.org/bots/api"
# Telegram publishes an index of every method plus one markdown page per method.
OFFICIAL_INDEX_URL = "https://core.telegram.org/bots/api.md"
OFFICIAL_METHOD_URL = "https://core.telegram.org/bots/api/methods/{name}.md"
_UA = {"User-Agent": "DazAIAgent/1.0"}

# Aliases for common mistaken/legacy method names
METHOD_ALIASES: dict[str, str] = {
    "deletemyprofilephoto": "removeMyProfilePhoto",
    "setbotname": "setMyName",
    "setbotdescription": "setMyDescription",
    "setbotshortdescription": "setMyShortDescription",
    "setbotphoto": "setMyProfilePhoto",
    "setpfp": "setMyProfilePhoto",
    "setgroupphoto": "setChatPhoto",
    "setgrouptitle": "setChatTitle",
    "setgroupdescription": "setChatDescription",
    "deletegroupphoto": "deleteChatPhoto",
}

MEDIA_KEY_MAP: dict[str, str] = {
    "sendphoto": "photo",
    "setchatphoto": "photo",
    "setmyprofilephoto": "photo",
    "senddocument": "document",
    "sendvideo": "video",
    "sendvideonote": "video_note",
    "sendanimation": "animation",
    "sendaudio": "audio",
    "sendvoice": "voice",
    "sendsticker": "sticker",
    "uploadstickerfile": "sticker",
    "setstickersetthumbnail": "thumbnail",
}

MEDIA_ALIASES: tuple[str, ...] = (
    "path",
    "file",
    "image",
    "photo_path",
    "local_path",
    "file_path",
    "image_path",
    "filepath",
    "filename",
    "file_name",
    "input_file",
    "url",
    "file_id",
    "media",
)

# Seeded core Telegram Bot API methods (auto-expanded dynamically via docs-bot-ycm4.onrender.com)
SEEDED_METHODS: dict[str, dict[str, Any]] = {
    "getMe": {"required": [], "optional": [], "requires_owner": False, "mutating": False, "idempotent": True},
    "getUpdates": {"required": [], "optional": ["offset", "limit", "timeout", "allowed_updates"], "requires_owner": False, "mutating": False, "idempotent": True},
    "getFile": {"required": ["file_id"], "optional": [], "requires_owner": False, "mutating": False, "idempotent": True},
    "getChat": {"required": ["chat_id"], "optional": [], "requires_owner": False, "mutating": False, "idempotent": True},
    "getChatAdministrators": {"required": ["chat_id"], "optional": [], "requires_owner": False, "mutating": False, "idempotent": True},
    "getChatMemberCount": {"required": ["chat_id"], "optional": [], "requires_owner": False, "mutating": False, "idempotent": True},
    "getChatMember": {"required": ["chat_id", "user_id"], "optional": [], "requires_owner": False, "mutating": False, "idempotent": True},
    "setMyName": {"required": [], "optional": ["name", "language_code"], "requires_owner": True, "mutating": True, "idempotent": True},
    "getMyName": {"required": [], "optional": ["language_code"], "requires_owner": False, "mutating": False, "idempotent": True},
    "setMyDescription": {"required": [], "optional": ["description", "language_code"], "requires_owner": True, "mutating": True, "idempotent": True},
    "getMyDescription": {"required": [], "optional": ["language_code"], "requires_owner": False, "mutating": False, "idempotent": True},
    "setMyShortDescription": {"required": [], "optional": ["short_description", "language_code"], "requires_owner": True, "mutating": True, "idempotent": True},
    "getMyShortDescription": {"required": [], "optional": ["language_code"], "requires_owner": False, "mutating": False, "idempotent": True},
    "setMyProfilePhoto": {"required": ["photo"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "removeMyProfilePhoto": {"required": [], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "setMyCommands": {"required": ["commands"], "optional": ["scope", "language_code"], "requires_owner": True, "mutating": True, "idempotent": True},
    "deleteMyCommands": {"required": [], "optional": ["scope", "language_code"], "requires_owner": True, "mutating": True, "idempotent": True},
    "getMyCommands": {"required": [], "optional": ["scope", "language_code"], "requires_owner": False, "mutating": False, "idempotent": True},
    "setChatTitle": {"required": ["chat_id", "title"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "setChatDescription": {"required": ["chat_id"], "optional": ["description"], "requires_owner": True, "mutating": True, "idempotent": True},
    "setChatPhoto": {"required": ["chat_id", "photo"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "deleteChatPhoto": {"required": ["chat_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "setChatPermissions": {"required": ["chat_id", "permissions"], "optional": ["use_independent_chat_permissions"], "requires_owner": True, "mutating": True, "idempotent": True},
    "pinChatMessage": {"required": ["chat_id", "message_id"], "optional": ["business_connection_id", "disable_notification"], "requires_owner": True, "mutating": True, "idempotent": True},
    "unpinChatMessage": {"required": ["chat_id"], "optional": ["business_connection_id", "message_id"], "requires_owner": True, "mutating": True, "idempotent": True},
    "unpinAllChatMessages": {"required": ["chat_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "banChatMember": {"required": ["chat_id", "user_id"], "optional": ["until_date", "revoke_messages"], "requires_owner": True, "mutating": True, "idempotent": True},
    "unbanChatMember": {"required": ["chat_id", "user_id"], "optional": ["only_if_banned"], "requires_owner": True, "mutating": True, "idempotent": True},
    "restrictChatMember": {"required": ["chat_id", "user_id", "permissions"], "optional": ["use_independent_chat_permissions", "until_date"], "requires_owner": True, "mutating": True, "idempotent": True},
    "promoteChatMember": {"required": ["chat_id", "user_id"], "optional": ["is_anonymous", "can_manage_chat", "can_delete_messages", "can_manage_video_chats", "can_restrict_members", "can_promote_members", "can_change_info", "can_invite_users", "can_post_stories", "can_edit_stories", "can_delete_stories", "can_post_messages", "can_edit_messages", "can_pin_messages", "can_manage_topics"], "requires_owner": True, "mutating": True, "idempotent": True},
    "createChatInviteLink": {"required": ["chat_id"], "optional": ["name", "expire_date", "member_limit", "creates_join_request"], "requires_owner": True, "mutating": True, "idempotent": False},
    "revokeChatInviteLink": {"required": ["chat_id", "invite_link"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "approveChatJoinRequest": {"required": ["chat_id", "user_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "declineChatJoinRequest": {"required": ["chat_id", "user_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "leaveChat": {"required": ["chat_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "sendMessage": {"required": ["chat_id", "text"], "optional": ["parse_mode", "reply_parameters", "reply_markup", "disable_notification", "message_thread_id", "link_preview_options"], "requires_owner": False, "mutating": True, "idempotent": False},
    "sendPhoto": {"required": ["chat_id", "photo"], "optional": ["caption", "parse_mode", "reply_parameters", "reply_markup", "message_thread_id"], "requires_owner": False, "mutating": True, "idempotent": False},
    "sendDocument": {"required": ["chat_id", "document"], "optional": ["caption", "parse_mode", "reply_parameters", "reply_markup", "message_thread_id"], "requires_owner": False, "mutating": True, "idempotent": False},
    "sendVideo": {"required": ["chat_id", "video"], "optional": ["caption", "parse_mode", "reply_parameters", "reply_markup", "message_thread_id"], "requires_owner": False, "mutating": True, "idempotent": False},
    "sendAnimation": {"required": ["chat_id", "animation"], "optional": ["caption", "parse_mode", "reply_parameters", "reply_markup", "message_thread_id"], "requires_owner": False, "mutating": True, "idempotent": False},
    "sendAudio": {"required": ["chat_id", "audio"], "optional": ["caption", "parse_mode", "reply_parameters", "reply_markup", "message_thread_id"], "requires_owner": False, "mutating": True, "idempotent": False},
    "sendVoice": {"required": ["chat_id", "voice"], "optional": ["caption", "parse_mode", "reply_parameters", "reply_markup", "message_thread_id"], "requires_owner": False, "mutating": True, "idempotent": False},
    "sendSticker": {"required": ["chat_id", "sticker"], "optional": ["reply_parameters", "reply_markup", "message_thread_id"], "requires_owner": False, "mutating": True, "idempotent": False},
    "sendPoll": {"required": ["chat_id", "question", "options"], "optional": ["is_anonymous", "type", "allows_multiple_answers"], "requires_owner": False, "mutating": True, "idempotent": False},
    "deleteMessage": {"required": ["chat_id", "message_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "editMessageText": {"required": ["text"], "optional": ["chat_id", "message_id", "inline_message_id", "parse_mode", "reply_markup"], "requires_owner": False, "mutating": True, "idempotent": True},
    "forwardMessage": {"required": ["chat_id", "from_chat_id", "message_id"], "optional": ["message_thread_id", "disable_notification"], "requires_owner": False, "mutating": True, "idempotent": False},
    "copyMessage": {"required": ["chat_id", "from_chat_id", "message_id"], "optional": ["caption", "parse_mode", "reply_markup", "message_thread_id"], "requires_owner": False, "mutating": True, "idempotent": False},
    "answerCallbackQuery": {"required": ["callback_query_id"], "optional": ["text", "show_alert", "url", "cache_time"], "requires_owner": False, "mutating": True, "idempotent": True},
    "createForumTopic": {"required": ["chat_id", "name"], "optional": ["icon_color", "icon_custom_emoji_id"], "requires_owner": True, "mutating": True, "idempotent": False},
    "editForumTopic": {"required": ["chat_id", "message_thread_id"], "optional": ["name", "icon_custom_emoji_id"], "requires_owner": True, "mutating": True, "idempotent": True},
    "closeForumTopic": {"required": ["chat_id", "message_thread_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "reopenForumTopic": {"required": ["chat_id", "message_thread_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "deleteForumTopic": {"required": ["chat_id", "message_thread_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "unpinAllForumTopicMessages": {"required": ["chat_id", "message_thread_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "getForumTopicIconStickers": {"required": [], "optional": [], "requires_owner": False, "mutating": False, "idempotent": True},
    "setMessageReaction": {"required": ["chat_id", "message_id"], "optional": ["reaction", "is_big"], "requires_owner": False, "mutating": True, "idempotent": True},
    "sendMediaGroup": {"required": ["chat_id", "media"], "optional": ["business_connection_id", "message_thread_id", "disable_notification", "protect_content", "reply_parameters"], "requires_owner": False, "mutating": True, "idempotent": False},
    "sendLocation": {"required": ["chat_id", "latitude", "longitude"], "optional": ["horizontal_accuracy", "live_period", "heading", "proximity_alert_radius", "message_thread_id", "reply_parameters", "reply_markup"], "requires_owner": False, "mutating": True, "idempotent": False},
    "stopPoll": {"required": ["chat_id", "message_id"], "optional": ["business_connection_id", "reply_markup"], "requires_owner": False, "mutating": True, "idempotent": True},
    "exportChatInviteLink": {"required": ["chat_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": False},
    "editChatInviteLink": {"required": ["chat_id", "invite_link"], "optional": ["name", "expire_date", "member_limit", "creates_join_request"], "requires_owner": True, "mutating": True, "idempotent": True},
    "getUserProfilePhotos": {"required": ["user_id"], "optional": ["offset", "limit"], "requires_owner": False, "mutating": False, "idempotent": True},
    "setChatAdministratorCustomTitle": {"required": ["chat_id", "user_id", "custom_title"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "deleteMessages": {"required": ["chat_id", "message_ids"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "sendChatAction": {"required": ["chat_id", "action"], "optional": ["business_connection_id", "message_thread_id"], "requires_owner": False, "mutating": True, "idempotent": True},
    "logOut": {"required": [], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "close": {"required": [], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "setWebhook": {"required": ["url"], "optional": ["certificate", "ip_address", "max_connections", "allowed_updates", "drop_pending_updates", "secret_token"], "requires_owner": True, "mutating": True, "idempotent": True},
    "deleteWebhook": {"required": [], "optional": ["drop_pending_updates"], "requires_owner": True, "mutating": True, "idempotent": True},
    "getWebhookInfo": {"required": [], "optional": [], "requires_owner": False, "mutating": False, "idempotent": True},
    "sendVenue": {"required": ["chat_id", "latitude", "longitude", "title", "address"], "optional": ["business_connection_id", "message_thread_id", "foursquare_id", "foursquare_type", "google_place_id", "google_place_type", "disable_notification", "protect_content", "reply_parameters", "reply_markup"], "requires_owner": False, "mutating": True, "idempotent": False},
    "sendContact": {"required": ["chat_id", "phone_number", "first_name"], "optional": ["business_connection_id", "message_thread_id", "last_name", "vcard", "disable_notification", "protect_content", "reply_parameters", "reply_markup"], "requires_owner": False, "mutating": True, "idempotent": False},
    "sendDice": {"required": ["chat_id"], "optional": ["business_connection_id", "message_thread_id", "emoji", "disable_notification", "protect_content", "reply_parameters", "reply_markup"], "requires_owner": False, "mutating": True, "idempotent": False},
    "sendVideoNote": {"required": ["chat_id", "video_note"], "optional": ["business_connection_id", "message_thread_id", "duration", "length", "thumbnail", "disable_notification", "protect_content", "reply_parameters", "reply_markup"], "requires_owner": False, "mutating": True, "idempotent": False},
    "sendPaidMedia": {"required": ["chat_id", "star_count", "media"], "optional": ["business_connection_id", "payload", "caption", "parse_mode", "caption_entities", "show_caption_above_media", "disable_notification", "protect_content", "reply_parameters", "reply_markup"], "requires_owner": False, "mutating": True, "idempotent": False},
    "forwardMessages": {"required": ["chat_id", "from_chat_id", "message_ids"], "optional": ["message_thread_id", "disable_notification", "protect_content"], "requires_owner": False, "mutating": True, "idempotent": False},
    "copyMessages": {"required": ["chat_id", "from_chat_id", "message_ids"], "optional": ["message_thread_id", "disable_notification", "protect_content", "remove_caption"], "requires_owner": False, "mutating": True, "idempotent": False},
    "editMessageCaption": {"required": [], "optional": ["business_connection_id", "chat_id", "message_id", "inline_message_id", "caption", "parse_mode", "caption_entities", "show_caption_above_media", "reply_markup"], "requires_owner": False, "mutating": True, "idempotent": True},
    "editMessageMedia": {"required": ["media"], "optional": ["business_connection_id", "chat_id", "message_id", "inline_message_id", "reply_markup"], "requires_owner": False, "mutating": True, "idempotent": True},
    "editMessageReplyMarkup": {"required": [], "optional": ["business_connection_id", "chat_id", "message_id", "inline_message_id", "reply_markup"], "requires_owner": False, "mutating": True, "idempotent": True},
    "editMessageLiveLocation": {"required": ["latitude", "longitude"], "optional": ["business_connection_id", "chat_id", "message_id", "inline_message_id", "live_period", "horizontal_accuracy", "heading", "proximity_alert_radius", "reply_markup"], "requires_owner": False, "mutating": True, "idempotent": True},
    "stopMessageLiveLocation": {"required": [], "optional": ["business_connection_id", "chat_id", "message_id", "inline_message_id", "reply_markup"], "requires_owner": False, "mutating": True, "idempotent": True},
    "banChatSenderChat": {"required": ["chat_id", "sender_chat_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "unbanChatSenderChat": {"required": ["chat_id", "sender_chat_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "createChatSubscriptionInviteLink": {"required": ["chat_id", "subscription_period", "subscription_price"], "optional": ["name"], "requires_owner": True, "mutating": True, "idempotent": False},
    "editChatSubscriptionInviteLink": {"required": ["chat_id", "invite_link"], "optional": ["name"], "requires_owner": True, "mutating": True, "idempotent": True},
    "setChatStickerSet": {"required": ["chat_id", "sticker_set_name"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "deleteChatStickerSet": {"required": ["chat_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "hideGeneralForumTopic": {"required": ["chat_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "unhideGeneralForumTopic": {"required": ["chat_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "unpinAllGeneralForumTopicMessages": {"required": ["chat_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "setChatMenuButton": {"required": [], "optional": ["chat_id", "menu_button"], "requires_owner": True, "mutating": True, "idempotent": True},
    "getChatMenuButton": {"required": [], "optional": ["chat_id"], "requires_owner": False, "mutating": False, "idempotent": True},
    "setMyDefaultAdministratorRights": {"required": [], "optional": ["rights", "for_channels"], "requires_owner": True, "mutating": True, "idempotent": True},
    "getMyDefaultAdministratorRights": {"required": [], "optional": ["for_channels"], "requires_owner": False, "mutating": False, "idempotent": True},
    "getUserChatBoosts": {"required": ["chat_id", "user_id"], "optional": [], "requires_owner": False, "mutating": False, "idempotent": True},
    "getBusinessConnection": {"required": ["business_connection_id"], "optional": [], "requires_owner": False, "mutating": False, "idempotent": True},
    "setUserEmojiStatus": {"required": ["user_id"], "optional": ["emoji_status_custom_emoji_id", "emoji_status_expiration_date"], "requires_owner": True, "mutating": True, "idempotent": True},
    "verifyUser": {"required": ["user_id"], "optional": ["custom_description"], "requires_owner": True, "mutating": True, "idempotent": True},
    "verifyChat": {"required": ["chat_id"], "optional": ["custom_description"], "requires_owner": True, "mutating": True, "idempotent": True},
    "removeUserVerification": {"required": ["user_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "removeChatVerification": {"required": ["chat_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "getAvailableGifts": {"required": [], "optional": [], "requires_owner": False, "mutating": False, "idempotent": True},
    "sendGift": {"required": ["gift_id"], "optional": ["user_id", "chat_id", "pay_for_upgrade", "text", "text_parse_mode", "text_entities"], "requires_owner": True, "mutating": True, "idempotent": False},
    "getStickerSet": {"required": ["name"], "optional": [], "requires_owner": False, "mutating": False, "idempotent": True},
    "getCustomEmojiStickers": {"required": ["custom_emoji_ids"], "optional": [], "requires_owner": False, "mutating": False, "idempotent": True},
    "uploadStickerFile": {"required": ["user_id", "sticker", "sticker_format"], "optional": [], "requires_owner": False, "mutating": True, "idempotent": False},
    "createNewStickerSet": {"required": ["user_id", "name", "title", "stickers"], "optional": ["sticker_type", "needs_repainting"], "requires_owner": False, "mutating": True, "idempotent": False},
    "addStickerToSet": {"required": ["user_id", "name", "sticker"], "optional": [], "requires_owner": False, "mutating": True, "idempotent": False},
    "setStickerPositionInSet": {"required": ["sticker", "position"], "optional": [], "requires_owner": False, "mutating": True, "idempotent": True},
    "deleteStickerFromSet": {"required": ["sticker"], "optional": [], "requires_owner": False, "mutating": True, "idempotent": True},
    "replaceStickerInSet": {"required": ["user_id", "name", "old_sticker", "sticker"], "optional": [], "requires_owner": False, "mutating": True, "idempotent": True},
    "setStickerEmojiList": {"required": ["sticker", "emoji_list"], "optional": [], "requires_owner": False, "mutating": True, "idempotent": True},
    "setStickerKeywords": {"required": ["sticker"], "optional": ["keywords"], "requires_owner": False, "mutating": True, "idempotent": True},
    "setStickerMaskPosition": {"required": ["sticker"], "optional": ["mask_position"], "requires_owner": False, "mutating": True, "idempotent": True},
    "setStickerSetTitle": {"required": ["name", "title"], "optional": [], "requires_owner": False, "mutating": True, "idempotent": True},
    "setStickerSetThumbnail": {"required": ["name", "user_id", "format"], "optional": ["thumbnail"], "requires_owner": False, "mutating": True, "idempotent": True},
    "setCustomEmojiStickerSetThumbnail": {"required": ["name"], "optional": ["custom_emoji_id"], "requires_owner": False, "mutating": True, "idempotent": True},
    "deleteStickerSet": {"required": ["name"], "optional": [], "requires_owner": False, "mutating": True, "idempotent": True},
    "answerInlineQuery": {"required": ["inline_query_id", "results"], "optional": ["cache_time", "is_personal", "next_offset", "button"], "requires_owner": False, "mutating": True, "idempotent": True},
    "answerWebAppQuery": {"required": ["web_app_query_id", "result"], "optional": [], "requires_owner": False, "mutating": True, "idempotent": True},
    "savePreparedInlineMessage": {"required": ["user_id", "result"], "optional": ["allow_user_chats", "allow_bot_chats", "allow_group_chats", "allow_channel_chats"], "requires_owner": False, "mutating": True, "idempotent": False},
    "sendInvoice": {"required": ["chat_id", "title", "description", "payload", "currency", "prices"], "optional": ["message_thread_id", "provider_token", "max_tip_amount", "suggested_tip_amounts", "start_parameter", "provider_data", "photo_url", "photo_size", "photo_width", "photo_height", "need_name", "need_phone_number", "need_email", "need_shipping_address", "send_phone_number_to_provider", "send_email_to_provider", "is_flexible", "disable_notification", "protect_content", "reply_parameters", "reply_markup"], "requires_owner": False, "mutating": True, "idempotent": False},
    "createInvoiceLink": {"required": ["title", "description", "payload", "currency", "prices"], "optional": ["business_connection_id", "provider_token", "subscription_period", "max_tip_amount", "suggested_tip_amounts", "provider_data", "photo_url", "photo_size", "photo_width", "photo_height", "need_name", "need_phone_number", "need_email", "need_shipping_address", "send_phone_number_to_provider", "send_email_to_provider", "is_flexible"], "requires_owner": False, "mutating": True, "idempotent": False},
    "answerShippingQuery": {"required": ["shipping_query_id", "ok"], "optional": ["shipping_options", "error_message"], "requires_owner": False, "mutating": True, "idempotent": True},
    "answerPreCheckoutQuery": {"required": ["pre_checkout_query_id", "ok"], "optional": ["error_message"], "requires_owner": False, "mutating": True, "idempotent": True},
    "getStarTransactions": {"required": [], "optional": ["offset", "limit"], "requires_owner": True, "mutating": False, "idempotent": True},
    "refundStarPayment": {"required": ["user_id", "telegram_payment_charge_id"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "editUserStarSubscription": {"required": ["user_id", "telegram_payment_charge_id", "is_canceled"], "optional": [], "requires_owner": True, "mutating": True, "idempotent": True},
    "setPassportDataErrors": {"required": ["user_id", "errors"], "optional": [], "requires_owner": False, "mutating": True, "idempotent": True},
    "sendGame": {"required": ["chat_id", "game_short_name"], "optional": ["business_connection_id", "message_thread_id", "disable_notification", "protect_content", "reply_parameters", "reply_markup"], "requires_owner": False, "mutating": True, "idempotent": False},
    "setGameScore": {"required": ["user_id", "score"], "optional": ["force", "disable_edit_message", "chat_id", "message_id", "inline_message_id"], "requires_owner": False, "mutating": True, "idempotent": True},
    "getGameHighScores": {"required": ["user_id"], "optional": ["chat_id", "message_id", "inline_message_id"], "requires_owner": False, "mutating": False, "idempotent": True},
}


def _to_unicode_bold(text: str) -> str:
    out: list[str] = []
    for ch in text:
        if "A" <= ch <= "Z":
            out.append(chr(0x1D5D4 + ord(ch) - ord("A")))
        elif "a" <= ch <= "z":
            out.append(chr(0x1D5EE + ord(ch) - ord("a")))
        elif "0" <= ch <= "9":
            out.append(chr(0x1D7EC + ord(ch) - ord("0")))
        else:
            out.append(ch)
    return "".join(out)


def _infer_method_flags(method_name: str) -> tuple[bool, bool, bool]:
    """Return (requires_owner, mutating, idempotent) for a dynamically discovered method."""
    ml = method_name.lower()
    is_get = ml.startswith("get")
    is_admin = ml.startswith((
        "setmy", "removemy", "deletemy", "setchat", "deletechat",
        "ban", "unban", "restrict", "promote", "pin", "unpin",
        "approve", "decline", "leavechat", "setwebhook", "deletewebhook",
        "createchatinvitelink", "revokechatinvitelink", "editchatinvitelink",
        "deletemessage", "deletemessages",
    ))
    mutating = not is_get
    idempotent = is_get or ml.startswith((
        "set", "delete", "remove", "unpin", "pin", "ban", "unban",
        "restrict", "promote", "approve", "decline", "revoke", "edit", "answer",
    ))
    return is_admin, mutating, idempotent


class DynamicMethodRegistry:
    """Dynamic Telegram Bot API method registry with automatic discovery via docs-bot."""

    def __init__(self, memory: Any, http_getter: Callable[[], requests.Session]) -> None:
        self.memory = memory
        self._http_getter = http_getter
        self._lock = threading.RLock()
        self._methods: dict[str, dict[str, Any]] = {}
        self._lower_index: dict[str, str] = {}
        self._query_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._docs_bot_down_until: float = 0.0
        self._core_docs_cache: tuple[float, list[dict[str, Any]]] | None = None
        self._official_loaded: float = 0.0
        self._method_docs_cache: dict[str, tuple[float, str]] = {}
        self._load_initial()

    def _load_initial(self) -> None:
        with self._lock:
            for name, spec in SEEDED_METHODS.items():
                self._register_locked(
                    {
                        "name": name,
                        "required": list(spec.get("required", [])),
                        "optional": list(spec.get("optional", [])),
                        "requires_owner": bool(spec.get("requires_owner", False)),
                        "mutating": bool(spec.get("mutating", True)),
                        "idempotent": bool(spec.get("idempotent", True)),
                        "description": spec.get("description", ""),
                        "source": "seed",
                    },
                    persist=False,
                )
            if self.memory is not None and hasattr(self.memory, "list_tg_methods"):
                try:
                    for row in self.memory.list_tg_methods():
                        self._register_locked(row, persist=False)
                except Exception:
                    pass

    def _register_locked(self, spec: dict[str, Any], persist: bool = True) -> dict[str, Any]:
        name = str(spec.get("name", "")).strip()
        if not name:
            return {}
        existing = self._methods.get(name, {})
        req = list(dict.fromkeys(spec.get("required", existing.get("required", []))))
        opt = list(dict.fromkeys(spec.get("optional", existing.get("optional", []))))
        opt = [p for p in opt if p not in req]
        inf_owner, inf_mut, inf_idem = _infer_method_flags(name)
        merged = {
            "name": name,
            "required": req,
            "optional": opt,
            "requires_owner": spec.get("requires_owner", existing.get("requires_owner", inf_owner)),
            "mutating": spec.get("mutating", existing.get("mutating", inf_mut)),
            "idempotent": spec.get("idempotent", existing.get("idempotent", inf_idem)),
            "description": str(spec.get("description") or existing.get("description") or "")[:400],
            "source": str(spec.get("source") or existing.get("source") or "docs_bot"),
        }
        self._methods[name] = merged
        self._lower_index[name.lower()] = name
        if persist and self.memory is not None and hasattr(self.memory, "save_tg_method"):
            try:
                self.memory.save_tg_method(merged)
            except Exception:
                pass
        return merged

    def canonical_name(self, method: str) -> str:
        clean = (method or "").strip().lstrip("/")
        if not clean:
            return ""
        low = clean.lower()
        if low in METHOD_ALIASES:
            return METHOD_ALIASES[low]
        with self._lock:
            return self._lower_index.get(low, clean)

    def get(self, method: str) -> dict[str, Any] | None:
        canon = self.canonical_name(method)
        with self._lock:
            return self._methods.get(canon) or self._methods.get(self._lower_index.get(canon.lower(), ""))

    def list_methods(self) -> list[str]:
        with self._lock:
            return sorted(self._methods.keys())

    def list_specs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(self._methods[k]) for k in sorted(self._methods.keys())]

    def register_custom_method(
        self,
        method: str,
        required: list[str] | None = None,
        optional: list[str] | None = None,
        description: str = "",
        requires_owner: bool | None = None,
        alias_for: str = "",
    ) -> dict[str, Any]:
        clean = (method or "").strip().lstrip("/")
        if not clean:
            return {"ok": False, "error": "Method name is required."}
        if alias_for and alias_for.strip():
            target = self.canonical_name(alias_for.strip())
            METHOD_ALIASES[clean.lower()] = target
            target_spec = self.get(target)
            if target_spec:
                return {"ok": True, "alias": clean, "target": target, "spec": target_spec}
        with self._lock:
            inf_owner, inf_mut, inf_idem = _infer_method_flags(clean)
            spec = self._register_locked(
                {
                    "name": clean,
                    "required": [str(x).strip() for x in (required or []) if str(x).strip()],
                    "optional": [str(x).strip() for x in (optional or []) if str(x).strip()],
                    "requires_owner": inf_owner if requires_owner is None else bool(requires_owner),
                    "mutating": inf_mut,
                    "idempotent": inf_idem,
                    "description": (description or "").strip(),
                    "source": "custom",
                },
                persist=True,
            )
        return {"ok": True, "method": clean, "spec": spec}

    def export_methods_markdown(self) -> str:
        specs = self.list_specs()
        lines = [
            "# Daz Telegram Bot API Methods Catalog",
            "",
            f"Total registered methods: **{len(specs)}**",
            "",
            "| Method | Required Params | Optional Params | Owner Only | Source |",
            "|---|---|---|---|---|",
        ]
        for s in specs:
            req = ", ".join(s.get("required") or []) or "-"
            opt_list = s.get("optional") or []
            opt = ", ".join(opt_list[:8]) + (f" (+{len(opt_list)-8} more)" if len(opt_list) > 8 else "") if opt_list else "-"
            own = "Yes" if s.get("requires_owner") else "No"
            src_tag = s.get("source") or "seed"
            lines.append(f"| `{s['name']}` | {req} | {opt} | {own} | {src_tag} |")
        lines.append("")
        return "\n".join(lines)

    def _parse_docs_html(self, html: str) -> list[dict[str, Any]]:
        """Parse Telegram Bot API methods & parameter tables from docs-bot or core.telegram.org HTML."""
        soup = BeautifulSoup(html or "", "html.parser")
        discovered: list[dict[str, Any]] = []
        seen_names: set[str] = set()

        # Look for headings or method containers
        for heading in soup.find_all(["h1", "h2", "h3", "h4", "strong", "code"]):
            txt = heading.get_text(" ", strip=True)
            # Extract camelCase method names starting with lowercase letter
            m_match = re.fullmatch(r"([a-z][A-Za-z0-9]{2,})", txt)
            if not m_match:
                continue
            m_name = m_match.group(1)
            if m_name in seen_names:
                continue

            desc_parts: list[str] = []
            req_params: list[str] = []
            opt_params: list[str] = []

            # Inspect sibling elements or parent card for description and parameter table/list
            container = heading.parent
            sib = heading.find_next_sibling()
            steps = 0
            while sib is not None and steps < 6:
                steps += 1
                if sib.name in ("h1", "h2", "h3", "h4"):
                    break
                if sib.name == "p":
                    desc_parts.append(sib.get_text(" ", strip=True))
                elif sib.name == "table":
                    for tr in sib.find_all("tr")[1:]:
                        cols = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
                        if not cols:
                            continue
                        p_name = cols[0].strip()
                        if not re.fullmatch(r"[a-z][a-z0-9_]*", p_name):
                            continue
                        row_text = " ".join(cols[1:]).lower()
                        if "optional" in row_text:
                            opt_params.append(p_name)
                        elif "yes" in row_text or "required" in row_text:
                            req_params.append(p_name)
                        else:
                            opt_params.append(p_name)
                    break
                elif sib.name in ("ul", "ol"):
                    for li in sib.find_all("li"):
                        li_txt = li.get_text(" ", strip=True)
                        pm = re.match(r"([a-z][a-z0-9_]*)\b", li_txt)
                        if pm:
                            p_name = pm.group(1)
                            if "optional" in li_txt.lower():
                                opt_params.append(p_name)
                            elif "required" in li_txt.lower():
                                req_params.append(p_name)
                            else:
                                opt_params.append(p_name)
                sib = sib.find_next_sibling()

            # Fallback: check table inside parent container if sibling scan found no table
            if not req_params and not opt_params and container is not None:
                tbl = container.find("table")
                if tbl is not None:
                    for tr in tbl.find_all("tr")[1:]:
                        cols = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
                        if not cols:
                            continue
                        p_name = cols[0].strip()
                        if not re.fullmatch(r"[a-z][a-z0-9_]*", p_name):
                            continue
                        row_text = " ".join(cols[1:]).lower()
                        if "optional" in row_text:
                            opt_params.append(p_name)
                        elif "yes" in row_text or "required" in row_text:
                            req_params.append(p_name)
                        else:
                            opt_params.append(p_name)

            seen_names.add(m_name)
            discovered.append(
                {
                    "name": m_name,
                    "required": req_params,
                    "optional": opt_params,
                    "description": " ".join(desc_parts)[:300],
                    "source": "docs_bot",
                }
            )
        return discovered

    def bootstrap_official_methods(self, force: bool = False) -> int:
        """Load EVERY method name from Telegram's official Bot API index into the registry.

        Lets the bot run any action the Bot API offers (including methods added after the seed list
        was written) with no per-request network lookups. Call from a background thread.
        Returns the number of newly registered methods.
        """
        now = time.time()
        if not force and self._official_loaded and (now - self._official_loaded) < 6 * 3600:
            return 0
        try:
            resp = self._http_getter().get(OFFICIAL_INDEX_URL, timeout=12, headers=_UA)
            resp.raise_for_status()
            text = resp.text
            if not isinstance(text, str):
                return 0
        except Exception as exc:
            logger.info("Official Bot API index unavailable: %s", exc)
            return 0

        new_specs: list[dict[str, Any]] = []
        for m in re.finditer(r"\[([a-z][A-Za-z0-9]{1,60})\]\(/bots/api/methods/[A-Za-z0-9]+\.md\)(?::\s*([^\n]*))?", text):
            name = m.group(1)
            with self._lock:
                if name in self._methods or name.lower() in self._lower_index:
                    continue
            new_specs.append({"name": name, "description": (m.group(2) or "").strip(), "source": "official_index"})
        registered: list[dict[str, Any]] = []
        with self._lock:
            for spec in new_specs:
                merged = self._register_locked(spec, persist=False)
                if merged:
                    registered.append(merged)
            if self._methods:
                self._official_loaded = now
        if registered and self.memory is not None:
            try:
                if hasattr(self.memory, "save_tg_methods"):
                    self.memory.save_tg_methods(registered)
            except Exception:
                pass
        logger.info("Official Bot API index loaded: %d new methods (registry=%d)", len(registered), len(self._methods))
        return len(registered)

    def method_docs(self, name: str, max_chars: int = 3500) -> str:
        """Fetch the official doc page for one method (cached 1h). Returns '' on any failure."""
        key = (name or "").strip().lower()
        if not re.fullmatch(r"[a-z][a-z0-9]{1,60}", key):
            return ""
        with self._lock:
            cached = self._method_docs_cache.get(key)
        if cached and (time.time() - cached[0]) < 3600:
            return cached[1]
        text = ""
        try:
            resp = self._http_getter().get(OFFICIAL_METHOD_URL.format(name=key), timeout=6, headers=_UA)
            if getattr(resp, "ok", False) and isinstance(resp.text, str):
                text = re.sub(r"[ \t]+", " ", resp.text)
                text = re.sub(r"\n{3,}", "\n\n", text).strip()[:max_chars]
        except Exception:
            text = ""
        if text:
            with self._lock:
                self._method_docs_cache[key] = (time.time(), text)
        return text

    def _local_matches(self, q: str) -> list[str]:
        q_low = q.lower().strip()
        tokens = [t for t in re.split(r"[\s_-]+", q_low) if len(t) >= 3]
        out: list[str] = []
        with self._lock:
            for name in self._methods:
                nl = name.lower()
                if q_low in nl or (tokens and all(tok in nl for tok in tokens)):
                    out.append(name)
        return out

    def discover(self, query: str, force_refresh: bool = False) -> dict[str, Any]:
        """Discover Telegram Bot API methods & parameters via docs-bot-ycm4.onrender.com and expand registry."""
        q = (query or "").strip()
        if not q:
            return {"ok": False, "error": "Search query is required.", "methods": []}

        cache_key = q.lower()
        now = time.time()
        with self._lock:
            cached = self._query_cache.get(cache_key)
            if not force_refresh and cached and (now - cached[0]) < 600:
                return cached[1]

        discovered_items: list[dict[str, Any]] = []
        fetch_error = ""
        url = f"{DOCS_SEARCH_URL}{quote_plus(q)}"
        exact_spec = self.get(q) if re.fullmatch(r"[A-Za-z][A-Za-z0-9]{2,}", q) else None
        # Local registry already knows this method (or the full official index is loaded and matches):
        # answer instantly instead of waiting on a slow third-party docs search.
        skip_net = exact_spec is not None or bool(self._official_loaded and self._local_matches(q))
        try:
            if skip_net:
                raise RuntimeError("temporarily skipped (local registry match)")
            # Circuit breaker: the free-tier docs-bot host cold-starts / times out often.
            # After a failure, skip it for 10 minutes instead of paying the timeout every time.
            if time.time() < self._docs_bot_down_until:
                raise RuntimeError("docs-bot temporarily skipped (recent failure)")
            resp = self._http_getter().get(url, timeout=3.5, headers={"User-Agent": "DazAIAgent/1.0"})
            resp.raise_for_status()
            ctype = (resp.headers.get("content-type") or "").lower()
            if "json" in ctype:
                data = resp.json()
                raw_items = data if isinstance(data, list) else (data.get("results") or data.get("methods") or [])
                for item in raw_items:
                    if isinstance(item, dict) and item.get("name"):
                        discovered_items.append(
                            {
                                "name": str(item["name"]),
                                "required": list(item.get("required") or []),
                                "optional": list(item.get("optional") or item.get("params") or []),
                                "description": str(item.get("description") or "")[:300],
                                "source": "docs_bot",
                            }
                        )
                    elif isinstance(item, dict) and item.get("html"):
                        discovered_items.extend(self._parse_docs_html(str(item["html"])))
            else:
                discovered_items = self._parse_docs_html(resp.text)
        except Exception as exc:
            fetch_error = str(exc)
            if "temporarily skipped" not in fetch_error:
                self._docs_bot_down_until = time.time() + 600

        # Fallback to official core.telegram.org/bots/api if docs-bot failed or returned nothing
        if not discovered_items and not skip_net:
            try:
                with self._lock:
                    core_cached = self._core_docs_cache
                if core_cached and (time.time() - core_cached[0]) < 3600:
                    all_core = core_cached[1]
                else:
                    core_resp = self._http_getter().get(CORE_DOCS_URL, timeout=6, headers={"User-Agent": "DazAIAgent/1.0"})
                    all_core = self._parse_docs_html(core_resp.text) if core_resp.ok else []
                    if all_core:
                        with self._lock:
                            self._core_docs_cache = (time.time(), all_core)
                if all_core:
                    q_tokens = [t for t in re.split(r"[\s_-]+", q.lower()) if t]
                    for item in all_core:
                        hay = f"{item['name']} {item.get('description', '')}".lower()
                        if all(t in hay for t in q_tokens):
                            item["source"] = "telegram_org"
                            discovered_items.append(item)
            except Exception as exc2:
                if not fetch_error:
                    fetch_error = str(exc2)

        registered: list[dict[str, Any]] = []
        to_persist: list[dict[str, Any]] = []
        with self._lock:
            for item in discovered_items[:25]:
                merged = self._register_locked(item, persist=False)
                if merged:
                    to_persist.append(merged)
                    registered.append(
                        {
                            "name": merged["name"],
                            "required": merged["required"],
                            "optional": merged["optional"],
                            "description": merged["description"],
                        }
                    )
        if to_persist and self.memory is not None:
            try:
                if hasattr(self.memory, "save_tg_methods"):
                    self.memory.save_tg_methods(to_persist)
                elif hasattr(self.memory, "save_tg_method"):
                    for m in to_persist:
                        self.memory.save_tg_method(m)
            except Exception:
                pass

        # Also include local registry matches so Layer 1 always gets useful results even offline
        if not registered:
            q_low = q.lower()
            with self._lock:
                for name, spec in self._methods.items():
                    if q_low in name.lower() or any(t in name.lower() for t in q_low.split() if len(t) >= 3):
                        registered.append(
                            {
                                "name": name,
                                "required": spec["required"],
                                "optional": spec["optional"],
                                "description": spec.get("description", ""),
                            }
                        )
            if not registered:
                close = difflib.get_close_matches(q_low, list(self._lower_index.keys()), n=8, cutoff=0.4)
                with self._lock:
                    for c in close:
                        cname = self._lower_index[c]
                        spec = self._methods[cname]
                        registered.append(
                            {
                                "name": cname,
                                "required": spec["required"],
                                "optional": spec["optional"],
                                "description": spec.get("description", ""),
                            }
                        )

        result = {
            "ok": True,
            "query": q,
            "docs_url": url,
            "methods": registered[:15],
            "registry_size": len(self._methods),
            "_next_step": "Now call telegram_api(method='<chosen_method>', params={...}) to execute. Do NOT reply to the user until telegram_api succeeds.",
        }
        if exact_spec is not None:
            official = self.method_docs(exact_spec["name"])
            if official:
                result["official_docs"] = official
        if fetch_error and not discovered_items and not skip_net:
            result["docs_fetch_note"] = f"Used local registry fallback ({fetch_error})"
        with self._lock:
            self._query_cache[cache_key] = (now, result)
        return result

    def resolve_or_discover(self, method: str) -> dict[str, Any] | None:
        spec = self.get(method)
        if spec is not None:
            return spec
        self.discover(method)
        return self.get(method)


@dataclass
class ParsedTelegramRequest:
    raw_method: str
    method: str
    params: dict[str, Any]
    request_id: str = ""
    chat_id: int = 0
    is_owner: bool = True
    turn_media_path: str = ""
    force: bool = False
    spec: dict[str, Any] | None = None
    require_jpg_images: bool = False


class TelegramExecutionLayer:
    """
    Layer 2: Deterministic Telegram Bot API Execution Engine.
    Tasks:
      1. Receive and parse the structured request from Layer 1.
      2. Validate parameters, permissions, rate limits, deduplication, and execute safely.
      3. Process Telegram's actual response and return a clean result to Layer 1.
    Bot tokens remain strictly encapsulated inside this layer.
    """

    def __init__(
        self,
        config: Config,
        memory: Any,
        http_getter: Callable[[], requests.Session],
        http_resetter: Callable[[], None],
        find_file_fn: Callable[[str], Path | None],
        resolve_path_fn: Callable[[str], Path],
        fetch_image_fn: Callable[[str], dict[str, Any]],
        post_fn: Callable[[str, dict[str, Any], bool], dict[str, Any]],
    ) -> None:
        self._config = config
        self._memory = memory
        self._http_getter = http_getter
        self._http_resetter = http_resetter
        self._find_file = find_file_fn
        self._resolve_path = resolve_path_fn
        self._fetch_image = fetch_image_fn
        self._post_fn = post_fn

        self.registry = DynamicMethodRegistry(memory, http_getter)
        self._dedup_lock = threading.Lock()
        self._in_flight: set[str] = set()
        self._recent_results: dict[str, tuple[float, dict[str, Any]]] = {}
        self._rate_limit_until: dict[str, float] = {}

    def _redact_token(self, text: str) -> str:
        tok = (self._config.telegram_bot_token or "").strip()
        if tok and tok in text:
            return text.replace(tok, "[REDACTED_TOKEN]")
        return text

    def _bot_url(self, method: str) -> str:
        return f"https://api.telegram.org/bot{self._config.telegram_bot_token}/{method}"

    def _file_url(self, file_path: str) -> str:
        return f"https://api.telegram.org/file/bot{self._config.telegram_bot_token}/{file_path}"

    # --- Task 1: Receive and Parse ---
    def parse_request(
        self,
        method: str,
        params: dict[str, Any] | str | None = None,
        *,
        request_id: str = "",
        chat_id: int = 0,
        is_owner: bool = True,
        turn_media_path: str = "",
        current_message_id: int = 0,
        reply_to_message_id: int = 0,
        previous_message_id: int = 0,
        force: bool = False,
    ) -> ParsedTelegramRequest:
        raw_method = (method or "").strip().lstrip("/")
        canon = self.registry.canonical_name(raw_method)
        spec = self.registry.get(canon) if canon else None
        if spec is None and canon:
            if re.fullmatch(r"[a-z][A-Za-z0-9]{2,}", canon):
                threading.Thread(
                    target=self.registry.discover,
                    args=(canon,),
                    daemon=True,
                ).start()
            else:
                spec = self.registry.resolve_or_discover(canon)
        if spec:
            canon = spec["name"]

        parsed_params: dict[str, Any] = {}
        if isinstance(params, dict):
            parsed_params = dict(params)
        elif isinstance(params, str) and params.strip():
            try:
                loaded = json.loads(params)
                if isinstance(loaded, dict):
                    parsed_params = loaded
            except Exception:
                parsed_params = {}

        for jkey in (
            "commands", "permissions", "reply_markup", "reply_parameters", "media",
            "reaction", "options", "message_ids", "prices", "results", "errors",
            "link_preview_options", "scope", "rights", "menu_button", "allowed_updates",
            "custom_emoji_ids", "stickers", "sticker", "emoji_list", "keywords",
        ):
            jval = parsed_params.get(jkey)
            if isinstance(jval, str) and jval.strip().startswith(("{", "[")):
                try:
                    parsed_params[jkey] = json.loads(jval)
                except Exception:
                    pass

        ml = canon.lower()
        require_jpg = ml == "setmyprofilephoto"

        # Normalize setMessageReaction emoji shorthand (e.g. "😁" or ["😁"] -> [{"type": "emoji", "emoji": "😁"}])
        if ml == "setmessagereaction" and "reaction" in parsed_params:
            rx = parsed_params["reaction"]
            if isinstance(rx, str) and rx.strip():
                parsed_params["reaction"] = [{"type": "emoji", "emoji": rx.strip()}]
            elif isinstance(rx, list):
                norm_rx = []
                for item in rx:
                    if isinstance(item, str) and item.strip():
                        norm_rx.append({"type": "emoji", "emoji": item.strip()})
                    elif isinstance(item, dict):
                        norm_rx.append(item)
                if norm_rx:
                    parsed_params["reaction"] = norm_rx

        # Resolve @username in user_id (or username param) from seen users in memory
        raw_uid = parsed_params.get("user_id")
        if isinstance(raw_uid, str) and raw_uid.strip():
            uid_s = raw_uid.strip()
            if uid_s.lstrip("-").isdigit():
                parsed_params["user_id"] = int(uid_s)
            else:
                uname = uid_s.lstrip("@").lower()
                if self._memory is not None and hasattr(self._memory, "recall"):
                    seen = self._memory.recall(f"_seen_user_{uname}").get("value")
                    if seen and str(seen).lstrip("-").isdigit():
                        parsed_params["user_id"] = int(seen)
        elif not raw_uid and isinstance(parsed_params.get("username"), str):
            uname = parsed_params["username"].strip().lstrip("@").lower()
            if uname and self._memory is not None and hasattr(self._memory, "recall"):
                seen = self._memory.recall(f"_seen_user_{uname}").get("value")
                if seen and str(seen).lstrip("-").isdigit():
                    parsed_params["user_id"] = int(seen)

        # Fallback for approveChatJoinRequest / declineChatJoinRequest if user_id omitted and a recent pending join exists
        if ml in {"approvechatjoinrequest", "declinechatjoinrequest"} and not parsed_params.get("user_id") and chat_id:
            if self._memory is not None and hasattr(self._memory, "recall"):
                pj_raw = self._memory.recall(f"_pending_join_{int(chat_id)}").get("value")
                if pj_raw:
                    try:
                        pj = json.loads(pj_raw)
                        if pj.get("user_id"):
                            parsed_params["user_id"] = int(pj["user_id"])
                    except Exception:
                        pass

        # Context fallback for chat_id if required or placeholder
        raw_cid = parsed_params.get("chat_id")
        if (not raw_cid or (isinstance(raw_cid, str) and raw_cid.strip().startswith("<"))) and chat_id:
            if (spec and "chat_id" in spec.get("required", [])) or ml in {
                "createforumtopic", "editforumtopic", "closeforumtopic", "reopenforumtopic", "deleteforumtopic",
                "pinchatmessage", "unpinchatmessage", "unpinallchatmessages", "setchatphoto", "deletechatphoto",
                "setchattitle", "setchatdescription", "setchatpermissions", "getchat", "getchatadministrators",
                "sendmessage", "sendphoto", "senddocument", "deletemessage", "setmessagereaction",
            }:
                parsed_params["chat_id"] = chat_id

        # Context fallback for message_id if missing or placeholder (<message_id>)
        raw_mid = parsed_params.get("message_id")
        is_mid_missing = raw_mid is None or raw_mid == "" or raw_mid == 0 or (isinstance(raw_mid, str) and raw_mid.strip().startswith("<"))
        fallback_mid = int(reply_to_message_id or previous_message_id or current_message_id or 0)
        if is_mid_missing and fallback_mid:
            if (spec and "message_id" in spec.get("required", [])) or ml in {
                "pinchatmessage", "unpinchatmessage", "deletemessage", "setmessagereaction",
            }:
                parsed_params["message_id"] = fallback_mid

        # Telegram plain-text title/name normalization
        if ml in {"setchattitle", "setmyname"}:
            tkey = "title" if ml == "setchattitle" else "name"
            if isinstance(parsed_params.get(tkey), str) and "**" in parsed_params[tkey]:
                parsed_params[tkey] = re.sub(
                    r"\*\*(.+?)\*\*",
                    lambda m: _to_unicode_bold(m.group(1)),
                    parsed_params[tkey],
                )

        # Normalize media parameters & aliases
        if ml in MEDIA_KEY_MAP:
            mkey = MEDIA_KEY_MAP[ml]
            if not parsed_params.get(mkey):
                for alias in MEDIA_ALIASES:
                    if parsed_params.get(alias):
                        parsed_params[mkey] = parsed_params.pop(alias)
                        break
            val = parsed_params.get(mkey)
            if isinstance(val, dict) and mkey == "photo":
                if ml == "setmyprofilephoto" and val.get("photo"):
                    val = val.get("photo")
                else:
                    fid = val.get("big_file_id") or val.get("small_file_id") or val.get("file_id")
                    if isinstance(fid, str) and fid:
                        parsed_params[mkey] = fid
                        val = fid
            if ml in {"setchatphoto", "setmyprofilephoto"} and isinstance(val, str) and val.startswith(("http://", "https://")):
                fetched = self._fetch_image(val)
                if fetched.get("path"):
                    parsed_params[mkey] = fetched["path"]
                    val = fetched["path"]
            if ml in {"setchatphoto", "setmyprofilephoto", "sendphoto"}:
                if (
                    not isinstance(val, str)
                    or not val.strip()
                    or (ml in {"setchatphoto", "setmyprofilephoto"} and self._find_file(val) is None)
                ) and turn_media_path:
                    if self._find_file(turn_media_path) is not None:
                        val = turn_media_path
                        parsed_params[mkey] = val
                elif (
                    ml in {"setchatphoto", "setmyprofilephoto"}
                    and isinstance(val, str)
                    and val.strip()
                    and self._find_file(val) is None
                    and not val.startswith(("http://", "https://"))
                ):
                    dl = self.execute("getFile", {"file_id": val.strip()}, is_owner=is_owner)
                    if dl.get("ok") and dl.get("local_path"):
                        val = dl["local_path"]
                        parsed_params[mkey] = val
            if ml == "setmyprofilephoto" and isinstance(val, str) and val:
                parsed_params[mkey] = {"type": "static", "photo": val}

        return ParsedTelegramRequest(
            raw_method=raw_method,
            method=canon,
            params=parsed_params,
            request_id=request_id.strip(),
            chat_id=int(chat_id or 0),
            is_owner=bool(is_owner),
            turn_media_path=turn_media_path,
            force=bool(force),
            spec=spec,
            require_jpg_images=require_jpg,
        )

    def _dedup_key(self, req: ParsedTelegramRequest) -> str | None:
        if req.request_id:
            return f"req:{req.method.lower()}:{req.request_id}"
        is_mutating = bool(req.spec.get("mutating")) if req.spec else not req.method.lower().startswith("get")
        if not is_mutating:
            return None
        try:
            canon_params = json.dumps(req.params, sort_keys=True, ensure_ascii=False, default=str)
        except Exception:
            canon_params = str(req.params)
        return f"mut:{req.method.lower()}:{canon_params}"

    # --- Task 2: Validate Parameters, Permissions & Execute ---
    def _validate_request(self, req: ParsedTelegramRequest) -> dict[str, Any] | None:
        if not req.method:
            return {"ok": False, "validation_error": True, "description": "Telegram API method name is required."}

        if not (self._config.telegram_bot_token or "").strip():
            return {"ok": False, "config_error": True, "description": "Telegram bot token is not configured in Layer 2."}

        # Permission check
        requires_owner = bool(req.spec.get("requires_owner")) if req.spec else _infer_method_flags(req.method)[0]
        if requires_owner and not req.is_owner:
            return {
                "ok": False,
                "error_code": 403,
                "permission_issue": True,
                "description": f"Permission denied: only the bot owner can execute {req.method}.",
            }

        # Ensure user_id is numeric if provided as an unresolved @username
        if "user_id" in req.params and req.params["user_id"] is not None:
            uid_val = req.params["user_id"]
            if isinstance(uid_val, str) and not uid_val.strip().lstrip("-").isdigit():
                return {
                    "ok": False,
                    "error_code": 400,
                    "validation_error": True,
                    "description": (
                        f"Cannot resolve '{uid_val}' to a numeric Telegram user_id yet. "
                        "Reply directly to that user's message or provide their numeric user_id."
                    ),
                }

        # Parameter check from dynamic registry
        if req.spec and req.spec.get("required"):
            missing = [
                p for p in req.spec["required"]
                if p not in req.params or req.params[p] is None or req.params[p] == ""
            ]
            if missing:
                return {
                    "ok": False,
                    "error_code": 400,
                    "validation_error": True,
                    "missing_params": missing,
                    "expected_params": {
                        "required": req.spec.get("required", []),
                        "optional": req.spec.get("optional", []),
                    },
                    "description": f"Missing required parameter(s) for {req.method}: {', '.join(missing)}.",
                }

        # Group-only methods cannot run in private chats (chat_id > 0)
        ml = req.method.lower()
        eff_cid = req.params.get("chat_id") or req.chat_id or 0
        try:
            eff_cid_int = int(eff_cid)
        except Exception:
            eff_cid_int = 0
        if eff_cid_int > 0 and ml in {
            "createforumtopic", "editforumtopic", "closeforumtopic", "reopenforumtopic", "deleteforumtopic",
            "setchattitle", "setchatdescription", "setchatphoto", "deletechatphoto", "setchatpermissions",
            "banchatmember", "unbanchatmember", "restrictchatmember", "promotechatmember", "createchatinvitelink",
        }:
            return {
                "ok": False,
                "error_code": 400,
                "validation_error": True,
                "description": f"{req.method} can only be used in a group/supergroup, not in a private chat.",
            }
        return None

    def _check_rate_limit(self, chat_key: str) -> dict[str, Any] | None:
        now = time.time()
        until = max(self._rate_limit_until.get("global", 0.0), self._rate_limit_until.get(chat_key, 0.0))
        wait = until - now
        if wait <= 0:
            return None
        if wait <= 5.0:
            time.sleep(wait)
            return None
        return {
            "ok": False,
            "error_code": 429,
            "rate_limited": True,
            "retry_after": round(wait, 1),
            "description": f"Telegram rate limit active. Retry after {round(wait, 1)}s.",
        }

    def _execute_with_retry_and_rate_limit(self, req: ParsedTelegramRequest) -> dict[str, Any]:
        chat_key = f"chat:{req.params.get('chat_id') or req.chat_id or 0}"
        rl_err = self._check_rate_limit(chat_key)
        if rl_err is not None:
            return rl_err

        url = self._bot_url(req.method)
        is_idem = bool(req.spec.get("idempotent", True)) if req.spec else _infer_method_flags(req.method)[2]
        max_attempts = 3 if is_idem else 2

        last_exc: Exception | None = None
        for attempt in range(max_attempts):
            try:
                resp = self._post_fn(url, req.params, req.require_jpg_images)
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_exc = exc
                self._http_resetter()
                if attempt + 1 < max_attempts:
                    time.sleep(0.35 * (attempt + 1))
                    continue
                return {"ok": False, "network_error": True, "description": self._redact_token(str(exc))}
            except Exception as exc:
                return {"ok": False, "description": self._redact_token(str(exc))}

            if isinstance(resp, dict) and resp.get("error_code") == 429:
                retry_after = float((resp.get("parameters") or {}).get("retry_after") or 1.0)
                self._rate_limit_until[chat_key] = time.time() + retry_after
                if retry_after <= 5.0 and attempt + 1 < max_attempts:
                    time.sleep(retry_after)
                    continue
                return {
                    "ok": False,
                    "error_code": 429,
                    "rate_limited": True,
                    "retry_after": retry_after,
                    "description": f"Too Many Requests: retry after {retry_after}s.",
                }
            return resp

        return {"ok": False, "network_error": True, "description": self._redact_token(str(last_exc or "Telegram request failed"))}

    # --- Task 3: Process Response ---
    def _process_response(self, req: ParsedTelegramRequest, resp: Any) -> dict[str, Any]:
        if not isinstance(resp, dict) or resp.get("ok") is not True:
            desc = str(resp.get("description") or "") if isinstance(resp, dict) else str(resp)
            desc = self._redact_token(desc)

            # Auto-download file_id if Telegram expects an InputFile upload
            if "inputfile" in desc.lower() and req.method.lower() in {"sendphoto", "senddocument", "sendvideo", "sendanimation"}:
                mkey = MEDIA_KEY_MAP[req.method.lower()]
                fid = req.params.get(mkey)
                if isinstance(fid, str) and fid and not fid.startswith(("http://", "https://")) and not self._find_file(fid):
                    dl = self.execute("getFile", {"file_id": fid}, is_owner=req.is_owner)
                    if dl.get("ok") and dl.get("local_path"):
                        retry_params = dict(req.params)
                        retry_params[mkey] = dl["local_path"]
                        return self.execute(
                            req.method,
                            retry_params,
                            is_owner=req.is_owner,
                            chat_id=req.chat_id,
                            turn_media_path=req.turn_media_path,
                            force=True,
                        )

            err = dict(resp) if isinstance(resp, dict) else {"ok": False, "description": desc}
            err["ok"] = False
            err["description"] = desc or "Telegram API error"
            desc_low = err["description"].lower()

            if err.get("error_code") == 403 or any(
                k in desc_low for k in ("not enough rights", "administrator", "admin", "permission", "forbidden", "chat_admin_required")
            ):
                err["permission_issue"] = True
                missing_right = self._infer_missing_right(req.method, desc_low)
                if missing_right:
                    err["missing_permission"] = missing_right
                err["hint"] = "Missing Telegram permission or admin right. Tell the user clearly which permission is needed."

            if err.get("error_code") in (400, 404):
                # Never block on the network here. A 400 on a known method (e.g. "not enough rights")
                # needs no docs lookup, and a 404 only needs local fuzzy suggestions.
                spec = self.registry.get(req.method)
                if err.get("error_code") == 404 and spec is None:
                    close = difflib.get_close_matches(
                        req.method.lower(), list(self.registry._lower_index.keys()), n=8, cutoff=0.5
                    )
                    if close:
                        err["suggested_methods"] = [self.registry._lower_index[c] for c in close]
                    err["docs_url"] = CORE_DOCS_URL
                    # Warm the registry for next time without making this reply wait.
                    threading.Thread(target=self.registry.discover, args=(req.method,), daemon=True).start()
                elif spec:
                    err["expected_params"] = {
                        "required": spec.get("required", []),
                        "optional": spec.get("optional", []),
                    }

            self._log_activity(req, ok=False, summary=f"Telegram {req.method} failed: {err['description']}", details={"method": req.method, "error_code": err.get("error_code"), "permission_issue": bool(err.get("permission_issue"))})
            return err

        out: dict[str, Any] = {"ok": True, "method": req.method}
        ml = req.method.lower()
        if ml == "setmyname":
            try:
                me_resp = self._post_fn(self._bot_url("getMe"), {}, False)
                out["getMe_response"] = me_resp
                if isinstance(me_resp, dict) and me_resp.get("ok") is True:
                    out["verified_name"] = me_resp.get("result", {}).get("first_name", "")
            except Exception as exc:
                out["getMe_error"] = self._redact_token(str(exc))
        elif ml == "getchat":
            photo_obj = (resp.get("result") or {}).get("photo")
            if isinstance(photo_obj, dict):
                fid = photo_obj.get("big_file_id") or photo_obj.get("small_file_id")
                if isinstance(fid, str) and fid:
                    dl = self.execute("getFile", {"file_id": fid}, is_owner=req.is_owner)
                    if dl.get("ok") and dl.get("local_path"):
                        out["photo_local_path"] = dl["local_path"]
                        out["photo_filename"] = dl.get("filename", "")
        elif ml == "getfile":
            file_path = (resp.get("result") or {}).get("file_path")
            if file_path:
                try:
                    dl_resp = self._http_getter().get(self._file_url(file_path), timeout=20)
                    dl_resp.raise_for_status()
                    local_name = Path(file_path).name or "telegram_file"
                    target = self._resolve_path(local_name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(dl_resp.content)
                    out["local_path"] = str(target)
                    out["filename"] = target.name
                except Exception as exc:
                    out["download_error"] = self._redact_token(str(exc))

        if not ml.startswith(("get", "send")):
            self._log_activity(req, ok=True, summary=f"Executed Telegram {req.method}", details={"method": req.method, "chat_id": self._safe_chat_id(req)})

        out["telegram_response"] = resp
        return out

    @staticmethod
    def _infer_missing_right(method: str, desc_low: str) -> str:
        ml = method.lower()
        if "change_info" in desc_low or ml in {"setchattitle", "setchatdescription", "setchatphoto", "deletechatphoto"}:
            return "can_change_info"
        if "pin" in desc_low or "pin" in ml:
            return "can_pin_messages"
        if "restrict" in desc_low or "ban" in ml or "restrict" in ml:
            return "can_restrict_members"
        if "promote" in desc_low or "promote" in ml:
            return "can_promote_members"
        if "delete" in desc_low or "deletemessage" in ml:
            return "can_delete_messages"
        if "invite" in desc_low or "invite" in ml or "joinrequest" in ml:
            return "can_invite_users"
        return ""

    @staticmethod
    def _safe_chat_id(req: ParsedTelegramRequest) -> int:
        raw = req.params.get("chat_id") or req.chat_id or 0
        return int(raw) if str(raw).lstrip("-").isdigit() else 0

    def _log_activity(self, req: ParsedTelegramRequest, ok: bool, summary: str, details: dict[str, Any]) -> None:
        if self._memory is None or not hasattr(self._memory, "log_activity"):
            return
        cid = self._safe_chat_id(req)
        action_type = "telegram_api_success" if ok else "telegram_api_error"
        clean_summary = self._redact_token(summary)

        def _write() -> None:
            try:
                self._memory.log_activity(
                    chat_id=cid,
                    action_type=action_type,
                    summary=clean_summary,
                    details=details,
                    source="telegram_api",
                )
            except Exception:
                pass

        threading.Thread(target=_write, daemon=True).start()

    def execute(
        self,
        method: str,
        params: dict[str, Any] | str | None = None,
        *,
        request_id: str = "",
        chat_id: int = 0,
        is_owner: bool = True,
        turn_media_path: str = "",
        current_message_id: int = 0,
        reply_to_message_id: int = 0,
        previous_message_id: int = 0,
        force: bool = False,
    ) -> dict[str, Any]:
        # Task 1: Receive and parse
        req = self.parse_request(
            method,
            params,
            request_id=request_id,
            chat_id=chat_id,
            is_owner=is_owner,
            turn_media_path=turn_media_path,
            current_message_id=current_message_id,
            reply_to_message_id=reply_to_message_id,
            previous_message_id=previous_message_id,
            force=force,
        )

        # Task 2a: Validate parameters & permissions
        val_err = self._validate_request(req)
        if val_err is not None:
            return val_err

        # Task 2b: Duplicate prevention (in-flight + short TTL cache for mutating calls)
        dkey = None if req.force else self._dedup_key(req)
        if dkey:
            with self._dedup_lock:
                now = time.time()
                # Prune stale entries
                stale = [k for k, (ts, _) in self._recent_results.items() if now - ts > 10.0]
                for k in stale:
                    del self._recent_results[k]
                if dkey in self._recent_results:
                    cached_res = dict(self._recent_results[dkey][1])
                    cached_res["deduplicated"] = True
                    return cached_res
                if dkey in self._in_flight:
                    return {
                        "ok": False,
                        "deduplicated": True,
                        "description": f"Duplicate request for {req.method} is already in progress.",
                    }
                self._in_flight.add(dkey)

        try:
            # Task 2c: Execute with rate-limit management & safe retries
            raw_resp = self._execute_with_retry_and_rate_limit(req)
            # Task 3: Process Telegram's actual response & return to Layer 1
            processed = self._process_response(req, raw_resp)
            if dkey and processed.get("ok") is True:
                with self._dedup_lock:
                    self._recent_results[dkey] = (time.time(), dict(processed))
            return processed
        finally:
            if dkey:
                with self._dedup_lock:
                    self._in_flight.discard(dkey)
